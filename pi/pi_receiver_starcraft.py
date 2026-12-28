# Copyright © 2026 김진욱 (Jinuk Kim). All rights reserved.

import os
import time
import signal
import threading
import subprocess
import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Int32
from pinky_interfaces.srv import SetLed
from geometry_msgs.msg import Twist

try:
    from pinkylib import Buzzer
    HAS_BUZZER = True
except ImportError:
    HAS_BUZZER = False


class PiReceiverNode(Node):
    def __init__(self, robot_ns):
        # 노드 생성 시 네임스페이스 지정 (예: /scv_1/pi_receiver_node)
        super().__init__('pi_receiver_node', namespace=robot_ns)
        self.robot_ns = robot_ns

        self.lcd_process = None
        self.pet_lcd_process = None          # [추가]
        self.pet_lcd_script = 'pet_lcd.py'   # [추가]        
        self.bringup_process = None
        self.led_server_process = None
        self.nav_process = None
        self.cam_process = None

        self.buzzer = None
        self.buzzer_lock = threading.Lock()
        self.siren_running = False
        self.init_buzzer()

        # 경로 설정
        self.lcd_dir = '/home/pinky/pinky_lcd/example'
        self.lcd_script = 'scv_play.py'
        self.cam_dir = '/home/pinky/camera_stream'
        self.cam_script = 'app.py'
        #self.map_path = '/home/pinky/pinky_map1.yaml'
        self.map_path = '/home/pinky/project_map2.yaml'

        # 토픽 이름 앞의 '/'를 제거하여 네임스페이스가 자동 적용되도록 설정 (예: /scv_1/nav_cmd)
        self.lcd_sub = self.create_subscription(String, 'lcd_cmd', self.lcd_callback, 10)
        self.bringup_sub = self.create_subscription(String, 'bringup_cmd', self.bringup_callback, 10)
        self.nav_sub = self.create_subscription(String, 'nav_cmd', self.nav_callback, 10)
        self.cam_sub = self.create_subscription(String, 'cam_cmd', self.cam_callback, 10)
        self.buzzer_sub = self.create_subscription(String, 'buzzer_cmd', self.buzzer_callback, 10)
        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)                # [추가]
        self.pet_sub = self.create_subscription(String, 'pet_cmd', self.pet_callback, 10)  # [추가]        

        # 스타크래프트 SCV 체력(HP 0~8) 및 피격 LED 제어용 토픽/서비스
        self.hp_sub = self.create_subscription(Int32, 'hp_cmd', self.hp_callback, 10)
        self.led_client = self.create_client(SetLed, 'set_led')

        self.get_logger().info(f'[{self.robot_ns}] SCV 수신기 가동 완료 (LCD + Bringup + LED + Nav2 + Camera + Buzzer + HP)')

    # --- HP(체력 8칸) LED 게이지 제어 ---
    def hp_callback(self, msg):
        hp = max(0, min(8, msg.data))
        self.update_hp_leds(hp)
        if hp < 8:
            threading.Thread(target=self.play_hit_sound, daemon=True).start()

    def update_hp_leds(self, hp):
        if not self.led_client.service_is_ready():
            return

        # 체력 비율에 따른 색상 변경 (높음: 초록, 중간: 노랑, 위험: 빨강)
        if hp >= 5:
            r, g, b = 0, 255, 0
        elif hp >= 3:
            r, g, b = 255, 180, 0
        else:
            r, g, b = 255, 0, 0

        # 살아있는 HP 칸 점등
        if hp > 0:
            req_on = SetLed.Request()
            req_on.command = 'set_pixel'
            req_on.pixels = list(range(hp))
            req_on.r, req_on.g, req_on.b = r, g, b
            self.led_client.call_async(req_on)

        # 닳아버린 HP 칸 소등
        if hp < 8:
            req_off = SetLed.Request()
            req_off.command = 'set_pixel'
            req_off.pixels = list(range(hp, 8))
            req_off.r, req_off.g, req_off.b = 0, 0, 0
            self.led_client.call_async(req_off)

        self.get_logger().info(f'[{self.robot_ns}] 현재 체력(HP): {hp}/8')

    # --- 부저(Buzzer) 초기화 및 경고음/사이렌/피격음 제어 ---
    def init_buzzer(self):
        if not HAS_BUZZER:
            self.get_logger().warn('pinkylib.Buzzer 모듈을 찾을 수 없어 부저 기능을 비활성화합니다.')
            return
        try:
            self.buzzer = Buzzer()
            self.buzzer.buzzer_start()
            self.buzzer.set_buzzer_freq(1000)
            self.buzzer.set_buzzer_duty(0)
            self.get_logger().info('pinkylib Buzzer 초기화 완료!')
        except Exception as e:
            self.get_logger().error(f'Buzzer 초기화 실패: {e}')
            self.buzzer = None

    def buzzer_callback(self, msg):
        cmd = msg.data.strip()
        if cmd == 'siren_on':
            self.start_siren()
        elif cmd == 'siren_off':
            self.stop_siren()
        elif cmd == 'hazard':
            threading.Thread(target=self.play_hazard_alarm, daemon=True).start()
        elif cmd == 'mining':
            threading.Thread(target=self.play_mining_sound, daemon=True).start()

    def play_hit_sound(self):
        """적에게 공격받아 HP가 1칸 닳을 때 나는 피격음"""
        if self.buzzer is None or self.siren_running:
            return
        with self.buzzer_lock:
            try:
                self.buzzer.set_buzzer_freq(330)
                self.buzzer.set_buzzer_duty(70)
                time.sleep(0.15)
                self.buzzer.set_buzzer_duty(0)
            except Exception:
                pass

    def play_mining_sound(self):
        """미네랄 채굴 완료 시 짧은 효과음"""
        if self.buzzer is None or self.siren_running:
            return
        with self.buzzer_lock:
            try:
                self.buzzer.set_buzzer_freq(1200)
                self.buzzer.set_buzzer_duty(50)
                time.sleep(0.08)
                self.buzzer.set_buzzer_duty(0)
            except Exception:
                pass

    def start_siren(self):
        if self.buzzer is None:
            return
        if not self.siren_running:
            self.siren_running = True
            threading.Thread(target=self._siren_loop, daemon=True).start()
            self.get_logger().info(f'[{self.robot_ns}] 🚨 협동 전투 경보 사이렌 시작!')

    def stop_siren(self):
        if self.siren_running:
            self.siren_running = False
            with self.buzzer_lock:
                if self.buzzer is not None:
                    try:
                        self.buzzer.set_buzzer_duty(0)
                    except Exception:
                        pass
            self.get_logger().info(f'[{self.robot_ns}] 🔕 전투 경보 사이렌 정지!')

    def _siren_loop(self):
        pattern = [
            (1800, 0.05), (0, 0.04),
            (2200, 0.06), (1400, 0.05),
            (0, 0.15),
            (2000, 0.04), (2400, 0.07), (0, 0.25)
        ]
        while self.siren_running and self.buzzer is not None:
            for freq, duration in pattern:
                if not self.siren_running:
                    break
                with self.buzzer_lock:
                    try:
                        if freq == 0:
                            self.buzzer.set_buzzer_duty(0)
                        else:
                            self.buzzer.set_buzzer_freq(freq)
                            self.buzzer.set_buzzer_duty(55)
                    except Exception:
                        pass
                time.sleep(duration)
        with self.buzzer_lock:
            if self.buzzer is not None:
                try:
                    self.buzzer.set_buzzer_duty(0)
                except Exception:
                    pass


    def play_hazard_alarm(self):
        if self.buzzer is None or self.siren_running:
            return
        with self.buzzer_lock:
            try:
                for _ in range(3):
                    self.buzzer.set_buzzer_freq(1568)
                    self.buzzer.set_buzzer_duty(65)
                    time.sleep(0.12)
                    self.buzzer.set_buzzer_duty(0)
                    time.sleep(0.08)
            except Exception:
                try:
                    self.buzzer.set_buzzer_duty(0)
                except Exception:
                    pass

    def close_buzzer(self):
        self.siren_running = False
        if self.buzzer is not None:
            try:
                self.buzzer.set_buzzer_duty(0)
                self.buzzer.close()
                self.buzzer = None
            except Exception:
                pass

    # --- 카메라 제어 로직 ---
    def cam_callback(self, msg):
        if msg.data == 'on':
            self.start_cam()
        elif msg.data == 'off':
            self.stop_cam()

    def start_cam(self):
        if self.cam_process is None or self.cam_process.poll() is not None:
            try:
                self.cam_process = subprocess.Popen(
                    ['python3', self.cam_script],
                    cwd=self.cam_dir,
                    preexec_fn=os.setsid
                )
                self.get_logger().info(f'[{self.robot_ns}] camera_stream/app.py 실행됨!')
            except Exception as e:
                self.get_logger().error(f'카메라 실행 실패: {e}')

    def stop_cam(self):
        if self.cam_process is not None and self.cam_process.poll() is None:
            try:
                os.killpg(os.getpgid(self.cam_process.pid), signal.SIGINT)
                self.cam_process = None
                self.get_logger().info(f'[{self.robot_ns}] camera_stream/app.py 종료됨!')
            except Exception as e:
                self.get_logger().error(f'카메라 종료 실패: {e}')

    # --- LCD 제어 로직 ---
    def lcd_callback(self, msg):
        if msg.data == 'on':
            self.start_lcd()
        elif msg.data == 'off':
            self.stop_lcd()

    def start_lcd(self):
        if self.lcd_process is None or self.lcd_process.poll() is not None:
            try:
                self.lcd_process = subprocess.Popen(
                    ['python3', self.lcd_script],
                    cwd=self.lcd_dir,
                    preexec_fn=os.setsid
                )
                self.get_logger().info(f'[{self.robot_ns}] scv_play.py LCD 실행됨!')
            except Exception as e:
                self.get_logger().error(f'LCD 실행 실패: {e}')

    def stop_lcd(self):
        if self.lcd_process is not None and self.lcd_process.poll() is None:
            try:
                os.killpg(os.getpgid(self.lcd_process.pid), signal.SIGKILL)
                self.lcd_process.wait(timeout=1.0)
                self.lcd_process = None
                self.get_logger().info(f'[{self.robot_ns}] scv_play.py LCD 종료됨!')
            except Exception as e:
                self.get_logger().error(f'LCD 종료 실패: {e}')


    # --- Bringup + LED Server 제어 로직 (네임스페이스 격리) ---
    def bringup_callback(self, msg):
        if msg.data == 'on':
            self.start_bringup()
        elif msg.data == 'off':
            self.stop_bringup()

    def start_bringup(self):
        if self.bringup_process is None or self.bringup_process.poll() is not None:
            try:
                cmd_bringup = f'ros2 launch pinky_bringup bringup_robot.launch.xml namespace:={self.robot_ns}'
                self.bringup_process = subprocess.Popen(
                    cmd_bringup,
                    shell=True,
                    executable='/bin/bash',
                    preexec_fn=os.setsid
                )
                self.get_logger().info(f'[{self.robot_ns}] pinky_bringup 실행됨!')
            except Exception as e:
                self.get_logger().error(f'Bringup 실행 실패: {e}')

        if self.led_server_process is None or self.led_server_process.poll() is not None:
            try:
                cmd_led = f'ros2 run pinky_led led_server --ros-args -r __ns:=/{self.robot_ns}'
                self.led_server_process = subprocess.Popen(
                    cmd_led,
                    shell=True,
                    executable='/bin/bash',
                    preexec_fn=os.setsid
                )
                self.get_logger().info(f'[{self.robot_ns}] pinky_led led_server 실행됨!')
            except Exception as e:
                self.get_logger().error(f'LED Server 실행 실패: {e}')



    def stop_bringup(self):
        if self.bringup_process is not None and self.bringup_process.poll() is None:
            try:
                os.killpg(os.getpgid(self.bringup_process.pid), signal.SIGINT)
                self.bringup_process = None
                self.get_logger().info(f'[{self.robot_ns}] pinky_bringup 종료됨!')
            except Exception as e:
                self.get_logger().error(f'Bringup 종료 실패: {e}')

        if self.led_server_process is not None and self.led_server_process.poll() is None:
            try:
                os.killpg(os.getpgid(self.led_server_process.pid), signal.SIGINT)
                self.led_server_process = None
                self.get_logger().info(f'[{self.robot_ns}] pinky_led led_server 종료됨!')
            except Exception as e:
                self.get_logger().error(f'LED Server 종료 실패: {e}')

    # --- Navigation 제어 로직 (다중 로봇 네임스페이스 적용) ---
    def nav_callback(self, msg):
        if msg.data == 'on':
            self.start_nav()
        elif msg.data == 'off':
            self.stop_nav()

    def start_nav(self):
        if self.nav_process is None or self.nav_process.poll() is not None:
            try:
                cmd_nav = (
                    f'ros2 launch pinky_navigation bringup_launch.xml '
                    f'use_namespace:=True '
                    f'namespace:={self.robot_ns} '
                     f'use_composition:=False '
                    f'map:={self.map_path}'
                )

                self.nav_process = subprocess.Popen(
                    cmd_nav,
                    shell=True,
                    executable='/bin/bash',
                    preexec_fn=os.setsid
                )
                self.get_logger().info(f'[{self.robot_ns}] Navigation 실행됨! (맵: {self.map_path})')
            except Exception as e:
                self.get_logger().error(f'Navigation 실행 실패: {e}')





    def stop_nav(self):
        if self.nav_process is not None and self.nav_process.poll() is None:
            try:
                os.killpg(os.getpgid(self.nav_process.pid), signal.SIGINT)
                self.nav_process = None
                self.get_logger().info(f'[{self.robot_ns}] Navigation 종료됨!')
            except Exception as e:
                self.get_logger().error(f'Navigation 종료 실패: {e}')

    # --- 펫 모드 제어 및 리액션 로직 ---
    def stop_pet_lcd(self):
        if self.pet_lcd_process is not None and self.pet_lcd_process.poll() is None:
            try:
                os.killpg(os.getpgid(self.pet_lcd_process.pid), signal.SIGKILL)
                self.pet_lcd_process.wait(timeout=1.0)
                self.pet_lcd_process = None
            except Exception:
                pass

    def pet_callback(self, msg):
        cmd = msg.data.strip()
        if cmd == 'pet_on':
            self.stop_lcd()  # 기존 scv_play.py 즉시 종료
            time.sleep(0.2)  # SPI/GPIO 하드웨어 해제 대기
            if self.pet_lcd_process is None or self.pet_lcd_process.poll() is not None:
                env = os.environ.copy()
                env['ROBOT_NS'] = self.robot_ns  # 현재 로봇 네임스페이스 명시적 전달
                self.pet_lcd_process = subprocess.Popen(
                    ['python3', self.pet_lcd_script],
                    cwd=self.lcd_dir,
                    env=env,
                    preexec_fn=os.setsid
                )
            self.get_logger().info(f'[{self.robot_ns}] 🐶 펫 모드 ON (전용 LCD 실행)')

        elif cmd == 'pet_off':
            self.stop_pet_lcd()  # 기존 pet_lcd.py 즉시 종료
            time.sleep(0.2)      # SPI/GPIO 하드웨어 해제 대기
            self.start_lcd()     # 기존 scv_play.py 복귀
            self.get_logger().info(f'[{self.robot_ns}] 🤖 펫 모드 OFF (FMS 복귀)')


        elif cmd == 'owner_found':
            threading.Thread(target=self.react_happy_wag, args=(2, [523, 659, 784]), daemon=True).start()

        elif cmd == 'rps_win':
            threading.Thread(target=self.react_happy_wag, args=(4, [523, 659, 784, 1046]), daemon=True).start()

        elif cmd == 'rps_lose':
            threading.Thread(target=self.react_rps_lose, daemon=True).start()

        elif cmd == 'rps_draw':
            self.set_all_leds(255, 200, 0)

    def set_all_leds(self, r, g, b):
        if self.led_client.service_is_ready():
            req = SetLed.Request()
            req.command = 'set_pixel'
            req.pixels = list(range(8))
            req.r, req.g, req.b = r, g, b
            self.led_client.call_async(req)

    def react_happy_wag(self, wag_count, melody_freqs):
        """주인 인식 및 가위바위보 승리 시: LED 점멸 + 부저 멜로디 + 책상 위 꼬리 흔들기"""
        self.set_all_leds(0, 255, 100)

        if self.buzzer is not None and not self.siren_running:
            with self.buzzer_lock:
                try:
                    for freq in melody_freqs:
                        self.buzzer.set_buzzer_freq(freq)
                        self.buzzer.set_buzzer_duty(60)
                        time.sleep(0.09)
                    self.buzzer.set_buzzer_duty(0)
                except Exception:
                    pass

        twist = Twist()
        for i in range(wag_count):
            self.set_all_leds(0, 255, 100) if i % 2 == 0 else self.set_all_leds(255, 220, 0)
            twist.angular.z = 2.4
            self.cmd_vel_pub.publish(twist)
            time.sleep(0.16)

            twist.angular.z = -2.4
            self.cmd_vel_pub.publish(twist)
            time.sleep(0.16)

        twist.angular.z = 0.0
        self.cmd_vel_pub.publish(twist)
        self.set_all_leds(0, 255, 0)

    def react_rps_lose(self):
        """가위바위보 패배 시: 빨간 LED + 아쉬운 하강 부저음"""
        self.set_all_leds(255, 30, 30)
        if self.buzzer is not None and not self.siren_running:
            with self.buzzer_lock:
                try:
                    for freq in [440, 392, 349, 293]:
                        self.buzzer.set_buzzer_freq(freq)
                        self.buzzer.set_buzzer_duty(50)
                        time.sleep(0.14)
                    self.buzzer.set_buzzer_duty(0)
                except Exception:
                    pass



def main(args=None):
    os.environ['ROS_DOMAIN_ID'] = '17'
    rclpy.init(args=args)
    robot_ns = os.environ.get('ROBOT_NS', 'scv_1').strip('/')
    node = PiReceiverNode(robot_ns)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close_buzzer()
        node.stop_pet_lcd()
        node.stop_lcd()
        node.stop_cam()
        node.stop_nav()
        node.stop_bringup()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
