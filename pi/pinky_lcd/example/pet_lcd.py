#!/usr/bin/env python3
import os
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from PIL import Image
from pinkylib import LCD

class PetLcdNode(Node):
    def __init__(self, robot_ns):
        super().__init__('pet_lcd_node', namespace=robot_ns)
        self.lcd = LCD()
        self.img_dir = '/home/pinky/pinky_lcd/example/pet_images'
        self.sub = self.create_subscription(String, 'pet_lcd_img', self.img_callback, 10)
        self.show_image('idle')

    def show_image(self, name):
        img_path = os.path.join(self.img_dir, f'{name}.png')
        if os.path.exists(img_path):
            img = Image.open(img_path).resize((240, 240))
            self.lcd.img_show(img)

    def img_callback(self, msg):
        self.show_image(msg.data.strip())

def main():
    os.environ['ROS_DOMAIN_ID'] = '17'
    rclpy.init()
    robot_ns = os.environ.get('ROBOT_NS', 'scv_1').strip('/')
    node = PetLcdNode(robot_ns)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
