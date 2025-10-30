#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import numpy as np


class ThermalRescalerWithHistogram(Node):
    """
    ROS2 node that rescales 16-bit thermal images to 8-bit based on histogram analysis
    and publishes a histogram visualization image.
    
    This version avoids cv_bridge to prevent NumPy 2.x compatibility issues.
    The node computes a histogram of pixel values, finds the range containing 90% of the data,
    rescales the image to use the full 8-bit range, and creates a histogram visualization.
    """
    
    def __init__(self):
        super().__init__('thermal_rescaler_node')
        
        # Create subscriber for thermal images
        self.thermal_sub = self.create_subscription(
            Image,
            '/thermal/image',
            self.thermal_callback,
            10  # QoS queue size
        )
        
        # Create publisher for rescaled images
        self.rescaled_pub = self.create_publisher(
            Image,
            '/thermal/image/rescaled',
            10  # QoS queue size
        )
        
        # Create publisher for histogram images
        self.histogram_pub = self.create_publisher(
            Image,
            '/thermal/image/histogram',
            10  # QoS queue size
        )
        
        self.get_logger().info('Thermal rescaler node started')
        self.get_logger().info('Subscribing to: /thermal/image')
        self.get_logger().info('Publishing to: /thermal/image/rescaled')
        self.get_logger().info('Publishing to: /thermal/image/histogram')
    
    def ros_image_to_numpy(self, img_msg):
        """
        Convert ROS Image message to numpy array without using cv_bridge.
        
        Args:
            img_msg: sensor_msgs/Image message
            
        Returns:
            numpy.ndarray: Image data as numpy array
        """
        # Convert bytes to numpy array
        if img_msg.encoding == '16UC1':
            # 16-bit unsigned single channel
            dtype = np.uint16
            channels = 1
        else:
            self.get_logger().error(f'Unsupported encoding: {img_msg.encoding}')
            return None
        
        # Convert data to numpy array
        np_arr = np.frombuffer(img_msg.data, dtype=dtype)
        
        # Reshape to image dimensions
        if channels == 1:
            image = np_arr.reshape((img_msg.height, img_msg.width))
        else:
            image = np_arr.reshape((img_msg.height, img_msg.width, channels))
        
        # Handle endianness if needed
        if img_msg.is_bigendian and dtype.itemsize > 1:
            image = image.byteswap()
        
        return image
    
    def numpy_to_ros_image(self, np_image, header, encoding='mono8'):
        """
        Convert numpy array to ROS Image message without using cv_bridge.
        
        Args:
            np_image: numpy array of image data
            header: original header from input message
            encoding: desired encoding for output
            
        Returns:
            sensor_msgs/Image: ROS image message
        """
        img_msg = Image()
        
        # Copy header
        img_msg.header = header
        
        # Set image properties
        img_msg.height = np_image.shape[0]
        img_msg.width = np_image.shape[1]
        img_msg.encoding = encoding
        img_msg.is_bigendian = 0  # Little endian
        
        # Calculate step (bytes per row)
        if encoding == 'mono8':
            img_msg.step = img_msg.width * 1  # 1 byte per pixel
        elif encoding == '16UC1':
            img_msg.step = img_msg.width * 2  # 2 bytes per pixel
        else:
            self.get_logger().error(f'Unsupported output encoding: {encoding}')
            return None
        
        # Convert numpy array to bytes
        img_msg.data = np_image.tobytes()
        
        return img_msg
    
    def compute_histogram_range(self, image_data, percentile=90):
        """
        Compute the range that contains the specified percentile of pixel values.
        
        Args:
            image_data: numpy array of image data
            percentile: percentage of data to include (default 90%)
            
        Returns:
            tuple: (min_val, max_val) representing the range
        """
        # Flatten the image to 1D array
        flat_data = image_data.flatten()
        
        # Remove any invalid values (e.g., zeros if they represent no-data)
        valid_data = flat_data[flat_data > 0]
        
        if len(valid_data) == 0:
            self.get_logger().warn('No valid thermal data found in image')
            return 0, 65535
        
        # Calculate percentile bounds (symmetric around median)
        lower_bound = (100 - percentile) / 2
        upper_bound = 100 - lower_bound
        
        min_val = np.percentile(valid_data, lower_bound)
        max_val = np.percentile(valid_data, upper_bound)
        
        self.get_logger().debug(f'Computed range: {min_val:.1f} - {max_val:.1f} '
                               f'({percentile}% of data)')
        
        return min_val, max_val
    
    def rescale_to_8bit(self, image_16bit, min_val, max_val):
        """
        Rescale 16-bit image to 8-bit using specified min/max range.
        
        Args:
            image_16bit: Input 16-bit image as numpy array
            min_val: Minimum value for rescaling
            max_val: Maximum value for rescaling
            
        Returns:
            numpy.ndarray: 8-bit rescaled image
        """
        # Clip values to the specified range
        clipped = np.clip(image_16bit, min_val, max_val)
        
        # Normalize to 0-1 range
        if max_val > min_val:
            normalized = (clipped - min_val) / (max_val - min_val)
        else:
            normalized = np.zeros_like(clipped, dtype=np.float64)
            self.get_logger().warn('Min and max values are equal, creating zero image')
        
        # Scale to 8-bit range (0-255)
        rescaled_8bit = (normalized * 255).astype(np.uint8)
        
        return rescaled_8bit
    
    def create_histogram_image(self, image_data, min_val, max_val, img_width=640, img_height=400):
        """
        Create a histogram visualization image showing the distribution and range markers.
        
        Args:
            image_data: numpy array of original 16-bit image data
            min_val: computed minimum value (5th percentile)
            max_val: computed maximum value (95th percentile)
            img_width: width of output histogram image
            img_height: height of output histogram image
            
        Returns:
            numpy.ndarray: 8-bit histogram visualization image
        """
        # Create histogram
        flat_data = image_data.flatten()
        valid_data = flat_data[flat_data > 0]
        
        if len(valid_data) == 0:
            # Return black image if no valid data
            return np.zeros((img_height, img_width), dtype=np.uint8)
        
        # Compute histogram with adaptive bins
        data_min = np.min(valid_data)
        data_max = np.max(valid_data)
        data_range = data_max - data_min
        
        # Use reasonable number of bins based on data range
        if data_range > 0:
            num_bins = min(256, max(50, int(data_range / 10)))
        else:
            num_bins = 50
        
        hist, bin_edges = np.histogram(valid_data, bins=num_bins, 
                                     range=(data_min, data_max))
        
        # Create histogram image
        hist_img = np.zeros((img_height, img_width), dtype=np.uint8)
        
        # Normalize histogram for display
        if np.max(hist) > 0:
            hist_normalized = hist.astype(np.float64) / np.max(hist)
        else:
            hist_normalized = hist.astype(np.float64)
        
        # Draw histogram bars
        margin = 40  # margin for labels
        plot_width = img_width - 2 * margin
        plot_height = img_height - 2 * margin
        
        # Background
        hist_img.fill(255)  # White background
        
        # Draw histogram bars
        bar_width = plot_width / len(hist)
        for i, val in enumerate(hist_normalized):
            bar_height = int(val * plot_height)
            x_start = margin + int(i * bar_width)
            x_end = margin + int((i + 1) * bar_width)
            y_start = margin + plot_height - bar_height
            y_end = margin + plot_height
            
            # Draw bar (black)
            if bar_height > 0:
                hist_img[y_start:y_end, x_start:x_end] = 50
        
        # Mark the computed range boundaries
        def value_to_x_pixel(value):
            if data_range > 0:
                normalized_pos = (value - data_min) / data_range
                return margin + int(normalized_pos * plot_width)
            else:
                return margin + plot_width // 2
        
        # Draw vertical lines for min_val and max_val (thicker lines)
        line_thickness = 5
        min_x = value_to_x_pixel(min_val)
        max_x = value_to_x_pixel(max_val)
        
        # Draw min line (dark gray, thicker)
        if 0 <= min_x < img_width:
            x_start = max(0, min_x - line_thickness//2)
            x_end = min(img_width, min_x + line_thickness//2)
            hist_img[margin:margin + plot_height, x_start:x_end] = 80
        
        # Draw max line (dark gray, thicker)
        if 0 <= max_x < img_width:
            x_start = max(0, max_x - line_thickness//2)
            x_end = min(img_width, max_x + line_thickness//2)
            hist_img[margin:margin + plot_height, x_start:x_end] = 80
        
        # Add simple text labels by drawing patterns (larger font)
        self.draw_simple_text(hist_img, f"range: {min_val:.0f} - {max_val:.0f}", 
                             10, img_height - 45, scale=2)
        self.draw_simple_text(hist_img, f"data: {data_min:.0f} - {data_max:.0f}", 
                             10, img_height - 20, scale=2)
        
        return hist_img
    
    def draw_simple_text(self, img, text, x, y, scale=3):
        """
        Draw simple text by creating pixel patterns (since we can't use cv2.putText).
        This is a basic implementation for essential labels with scalable font size.
        
        Args:
            img: image array to draw on
            text: text string to draw
            x, y: position coordinates
            scale: font scaling factor (default 3 for larger text)
        """
        # Simple 5x3 pixel font patterns for digits and basic characters
        char_patterns = {
            '0': np.array([[1,1,1],[1,0,1],[1,0,1],[1,0,1],[1,1,1]]),
            '1': np.array([[0,1,0],[1,1,0],[0,1,0],[0,1,0],[1,1,1]]),
            '2': np.array([[1,1,1],[0,0,1],[1,1,1],[1,0,0],[1,1,1]]),
            '3': np.array([[1,1,1],[0,0,1],[1,1,1],[0,0,1],[1,1,1]]),
            '4': np.array([[1,0,1],[1,0,1],[1,1,1],[0,0,1],[0,0,1]]),
            '5': np.array([[1,1,1],[1,0,0],[1,1,1],[0,0,1],[1,1,1]]),
            '6': np.array([[1,1,1],[1,0,0],[1,1,1],[1,0,1],[1,1,1]]),
            '7': np.array([[1,1,1],[0,0,1],[0,1,0],[1,0,0],[1,0,0]]),
            '8': np.array([[1,1,1],[1,0,1],[1,1,1],[1,0,1],[1,1,1]]),
            '9': np.array([[1,1,1],[1,0,1],[1,1,1],[0,0,1],[1,1,1]]),
            ' ': np.array([[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0]]),
            ':': np.array([[0,0,0],[1,0,0],[0,0,0],[1,0,0],[0,0,0]]),
            '-': np.array([[0,0,0],[0,0,0],[1,1,1],[0,0,0],[0,0,0]]),
            '.': np.array([[0,0,0],[0,0,0],[0,0,0],[0,0,0],[1,0,0]]),
            'r': np.array([[1,1,0],[1,0,1],[1,1,0],[1,0,0],[1,0,0]]),
            'a': np.array([[0,1,0],[1,0,1],[1,1,1],[1,0,1],[1,0,1]]),
            'n': np.array([[1,1,0],[1,0,1],[1,0,1],[1,0,1],[1,0,1]]),
            'g': np.array([[1,1,1],[1,0,0],[1,0,1],[1,0,1],[1,1,1]]),
            'e': np.array([[1,1,1],[1,0,0],[1,1,0],[1,0,0],[1,1,1]]),
            'd': np.array([[1,1,0],[1,0,1],[1,0,1],[1,0,1],[1,1,0]]),
            't': np.array([[1,1,1],[0,1,0],[0,1,0],[0,1,0],[0,1,0]]),
        }
        
        base_char_width = 3
        base_char_height = 5
        scaled_char_width = (base_char_width + 1) * scale  # +1 for spacing
        scaled_char_height = base_char_height * scale
        
        current_x = x
        for char in text:
            if char.lower() in char_patterns:
                pattern = char_patterns[char.lower()]
                
                # Check bounds
                if (current_x + scaled_char_width <= img.shape[1] and 
                    y + scaled_char_height <= img.shape[0]):
                    
                    # Draw scaled character
                    for i in range(base_char_height):
                        for j in range(base_char_width):
                            if pattern[i, j] == 1:
                                # Draw scaled pixel block
                                for di in range(scale):
                                    for dj in range(scale):
                                        pixel_y = y + i * scale + di
                                        pixel_x = current_x + j * scale + dj
                                        if (0 <= pixel_y < img.shape[0] and 
                                            0 <= pixel_x < img.shape[1]):
                                            img[pixel_y, pixel_x] = 0  # Black text
            
            current_x += scaled_char_width
    
    def thermal_callback(self, msg):
        """
        Callback function for processing thermal images.
        
        Args:
            msg: sensor_msgs/Image message containing thermal data
        """
        try:
            # Convert ROS image message to numpy array
            thermal_image = self.ros_image_to_numpy(msg)
            
            if thermal_image is None:
                return
            
            self.get_logger().debug(f'Received thermal image: {thermal_image.shape}, '
                                   f'dtype: {thermal_image.dtype}')
            self.get_logger().debug(f'Value range: {np.min(thermal_image)} - {np.max(thermal_image)}')
            
            # Compute histogram and find 90% range
            min_val, max_val = self.compute_histogram_range(thermal_image, percentile=99)
            
            # Rescale to 8-bit
            rescaled_image = self.rescale_to_8bit(thermal_image, min_val, max_val)
            
            # Create histogram visualization
            histogram_image = self.create_histogram_image(thermal_image, min_val, max_val)
            
            # Convert rescaled image back to ROS image message
            rescaled_msg = self.numpy_to_ros_image(rescaled_image, msg.header, encoding='mono8')
            
            # Convert histogram image to ROS image message
            histogram_msg = self.numpy_to_ros_image(histogram_image, msg.header, encoding='mono8')
            
            if rescaled_msg is None or histogram_msg is None:
                return
            
            # Publish both images
            self.rescaled_pub.publish(rescaled_msg)
            self.histogram_pub.publish(histogram_msg)
            
            self.get_logger().debug(f'Published rescaled image: {rescaled_image.shape}, '
                                   f'dtype: {rescaled_image.dtype}')
            self.get_logger().debug(f'Published histogram image: {histogram_image.shape}')
            self.get_logger().debug(f'Rescaled range: {np.min(rescaled_image)} - {np.max(rescaled_image)}')
            
        except Exception as e:
            self.get_logger().error(f'Error processing thermal image: {str(e)}')


def main(args=None):
    """
    Main function to initialize and run the thermal rescaler node.
    """
    rclpy.init(args=args)
    
    try:
        # Create and run the node
        thermal_rescaler = ThermalRescalerWithHistogram()
        
        # Spin the node to process callbacks
        rclpy.spin(thermal_rescaler)
        
    except KeyboardInterrupt:
        print('\nShutting down thermal rescaler node...')
    
    finally:
        # Clean shutdown
        if 'thermal_rescaler' in locals():
            thermal_rescaler.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
