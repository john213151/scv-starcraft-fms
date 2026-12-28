# scv-starcraft-fms



"pet mode add"
"rock paper scissor battle function add"

<img width="1408" height="1052" alt="scv_rps_paper_detect" src="https://github.com/user-attachments/assets/9da7c27c-8b98-4bfb-bd3d-0a34e3aab017" />
<img width="1408" height="1052" alt="scv_rps_scissor_detect" src="https://github.com/user-attachments/assets/018768c5-4257-40b8-b5bd-270464d172f2" />
<img width="1408" height="1052" alt="scv_rps_rock_detect" src="https://github.com/user-attachments/assets/a1854475-2653-4b8e-8480-8ba18f6a63e7" />


"pet mode's r p s function video"

https://github.com/user-attachments/assets/9a48e88c-8b57-4ea2-8e7d-7962d55693fc





<img width="842" height="614" alt="starcraft_scv_terminal" src="https://github.com/user-attachments/assets/1a3f349f-72ce-41bc-b812-323ce5da5911" />


https://github.com/user-attachments/assets/538afc8a-7f48-4f1b-809c-077d4a05f398


<img width="3024" height="4032" alt="IMG_1933" src="https://github.com/user-attachments/assets/e5f01ac6-ba28-4f04-b8b1-7221bd9f789b" />
<img width="3024" height="4032" alt="IMG_1931" src="https://github.com/user-attachments/assets/65b32973-d794-44d1-9c0b-3ddb4d2c0d86" />
<img width="3024" height="4032" alt="IMG_1932" src="https://github.com/user-attachments/assets/6bd5920e-0eaf-49ec-9eeb-d697ecd19577" />
<img width="3024" height="4032" alt="IMG_1934" src="https://github.com/user-attachments/assets/a919860d-e34a-4b91-be69-f967ca46030b" />

'scv2 terminal & scv2 enemy detect'
<img width="1408" height="1052" alt="starcraft_scv2_enemy_detect" src="https://github.com/user-attachments/assets/0eab1dd4-c45c-49b7-803a-430de4f92ad3" />
<img width="1408" height="1052" alt="starcraft_scv2" src="https://github.com/user-attachments/assets/bdd69816-c2b0-4ae8-9532-793ee5811619" />
<img width="842" height="614" alt="scv2_terminal" src="https://github.com/user-attachments/assets/f3d75b13-0383-4799-a750-68b8b4a507f5" />

'scv3 terminal & scv3 enemy detect'
<img width="1408" height="1052" alt="starcraft_scv3_enemy_detect" src="https://github.com/user-attachments/assets/59faf54b-5729-41d4-b52c-0073d33356ea" />
<img width="1408" height="1052" alt="starcfraft_scv3_capture" src="https://github.com/user-attachments/assets/5346b613-6341-4b2b-beec-ac7c14d8b54a" />


<img width="1408" height="1052" alt="starcraft_scv3_rps" src="https://github.com/user-attachments/assets/6d4a9d85-ad82-4ca0-8e6f-5cb21d786712" />
<img width="842" height="614" alt="scv3_terminal" src="https://github.com/user-attachments/assets/0facdfaf-ff12-4df2-9ee0-8ea27475fa68" />



https://github.com/user-attachments/assets/2137ef69-a0b4-4201-90a6-6154139465fc




https://github.com/user-attachments/assets/ee0dc04b-9ade-4f33-98b9-343da9163219



1. 하위(개별 로봇) 레벨의 센서 융합

라즈베리파이 쪽 코드(PiReceiverNode)에서 실행하는 pinky_navigation과 pinky_bringup 내부에서 기본 센서 융합이 일어납니다.
• 라이다(/scan) + 바퀴 엔코더(Odometry) + IMU: 로봇이 현재 지도(project_map2.yaml) 위 어디에 있는지(amcl_pose) 정확히 알아내기 위해 라이다 거리 데이터와 바퀴 회전수를 융합하여 위치를 추정합니다.

2. 상위(관제 시스템) 레벨의 비전 + 위치 센서 융합 (이 코드의 핵심!)

관제 PC 쪽 코드(StarCraftFMSWindow, FMSController)에서 직접 구현하신 고급 하이브리드 센서 융합 로직이 매우 인상적입니다.
• 카메라(비전) + 라이다 위치(amcl_pose)의 좌표계 융합 (report_enemy_sighting 함수):
	1. 카메라(YOLOv8 + ArUco 마커): 영상 속 적군의 바운딩 박스 크기와 위치를 분석해 '로봇 기준 상대 거리(est_dist)와 각도(est_angle)'를 계산해 냅니다.
	2. 라이다 기반 위치(amcl_pose): 라이다가 계산해 준 로봇 자신의 '지도 상의 절대 좌표(x, y)와 바라보는 방향(yaw)'을 가져옵니다.
	3. 융합 결과: 이 두 센서 데이터를 삼각함수(spotter.x + rel_dist * math.cos(spotter.yaw + rel_angle))로 합쳐서, 카메라로 본 적군의 위치를 전체 지도(World) 좌표계 상의 정확한 위치(ex, ey)로 변환해 냅니다.
• 비전(YOLOv8) + 마커(ArUco) 이중 백업 융합 (process_vision 함수):
	• 딥러닝 객체 탐지(YOLOv8)로 적을 먼저 찾고, 만약 탐지에 실패하면 즉시 ArUco 마커(ID 42) 인식으로 전환해 인식률을 극대화했습니다.
• 다중 로봇 간 센서 데이터 공유(협동 인지):
	• scv_1의 카메라가 포착한 적 좌표를 중앙 관제(FMSController)를 통해 scv_2, scv_3의 Nav2 목표 좌표로 실시간 공유하여, 3대가 동시에 적을 120도 각도로 포위(COMBAT_COOP)하도록 융합 제어하고 있습니다.




## 📁 프로젝트 구조 (Directory Structure)

```text
.
└── scv-starcraft-fms
    ├── pi
    │   ├── camera_stream
    │   │   ├── app.py
    │   │   └── templates
    │   │       └── index.html
    │   ├── must_add_in_pi
    │   │   ├── origin_file
    │   │   │   ├── bringup_launch.xml
    │   │   │   ├── bringup_robot.launch.xml
    │   │   │   └── nav2_params.yaml
    │   │   └── revision_file
    │   │       ├── bringup_launch.xml
    │   │       ├── bringup_robot.launch.xml
    │   │       └── nav2_params.yaml
    │   ├── nav2_params.yaml
    │   ├── pinky_buzzer.ipynb
    │   ├── pinky_lcd
    │   │   ├── example
    │   │   │   ├── busted-police.gif
    │   │   │   ├── cat-cat-dance.gif
    │   │   │   ├── catpopo.gif
    │   │   │   ├── catpopo.py
    │   │   │   ├── cops-police.gif
    │   │   │   ├── example.gif
    │   │   │   ├── example.jpg
    │   │   │   ├── MaruBuri-Bold.ttf
    │   │   │   ├── onthemove-driving-working-cat.gif
    │   │   │   ├── orange-cat-cat-hitting-cat.gif
    │   │   │   ├── pet_images
    │   │   │   │   ├── countdown.png
    │   │   │   │   ├── draw.png
    │   │   │   │   ├── idle.png
    │   │   │   │   ├── lose.png
    │   │   │   │   ├── paper.png
    │   │   │   │   ├── rock.png
    │   │   │   │   ├── scissors.png
    │   │   │   │   └── win.png
    │   │   │   ├── pet_lcd.py
    │   │   │   ├── play_cam.py
    │   │   │   ├── play_gif.py
    │   │   │   ├── shocked-shocked-cat.gif
    │   │   │   ├── show_img.py
    │   │   │   ├── show_text_font.py
    │   │   │   ├── show_text_input.py
    │   │   │   └── show_text.py
    │   │   └── lcd_test.py
    │   ├── pinky_map1.pgm
    │   ├── pinky_map1.yaml
    │   ├── pi_receiver2.py
    │   ├── pi_receiver3.py
    │   ├── pi_receiver.py
    │   ├── pi_receiver_starcraft.py
    │   ├── pi_receiver_starcraft.txt
    │   ├── police_map3.pgm
    │   ├── police_map3.yaml
    │   ├── police_map4.pgm
    │   ├── police_map4.yaml
    │   ├── police_map.pgm
    │   ├── police_map.yaml
    │   ├── pyinky_jupyter.ipynb
    │   ├── scv_play.py
    │   └── scv-starcraft.gif
    ├── README.md
    └── user
        ├── exe2.py
        ├── exe3.py
        ├── exe4.py
        ├── exe5.py
        ├── exe6.py
        ├── exe7.py
        ├── exe8.py
        ├── exe9.py
        ├── exe.py
        ├── exe_starcraft_fms2.py
        ├── exe_starcraft_fms.py
        ├── flask_clien.py
        ├── multi_scv.rviz
        ├── my_map.pgm
        ├── my_map.yaml
        ├── pet_mode_description.txt
        ├── pinky_911_led2.py
        ├── pinky_911_led.py
        ├── pinky_buzzer.ipynb
        ├── pinky_controll.ipynb
        ├── pinky_map1.pgm
        ├── pinky_map1.yaml
        ├── pinky_tsm.py
        ├── play_gif.py
        ├── police_map3.pgm
        ├── police_map3.yaml
        ├── police_map4.pgm
        ├── police_map4.yaml
        ├── police_map5.pgm
        ├── police_map5.yaml
        ├── police_map.pgm
        ├── police_map.yaml
        ├── project_map1.pgm
        ├── project_map1.yaml
        ├── project_map2.pgm
        ├── project_map2.yaml
        ├── pyinky_jupyter.ipynb
        ├── scv_fms.rviz
        ├── use_sim_time:=true
        └── yolov8n.pt

12 directories, 94 files

```
<img width="1772" height="999" alt="starcraft_fms_good_work" src="https://github.com/user-attachments/assets/148960b3-75f0-4da1-a1cd-03e0f59d90e9" />

<img width="1772" height="999" alt="starcraft_good_work2" src="https://github.com/user-attachments/assets/6b8533dc-cef1-446b-837d-1f221a776ce2" />


pi에 ssh@pinky192.168.xx.xx로 입력 후 (xx.xx는 기기마다 다름)
pi터미널에 ROBOT_NS=scv_1 python3 pi_receiver_starcraft.py 입력. 
(ROBOT_NS는 scv_1 or scv_2 or scv_3,선택)

pinky@raspi:~$ ROBOT_NS=scv_1 python3 pi_receiver_starcraft.py
[INFO] [1795160170.411390675] [scv_1.pi_receiver_node]: pinkylib Buzzer 초기화 완료!
[INFO] [1795160170.419008288] [scv_1.pi_receiver_node]: [scv_1] SCV 수신기 가동 완료 (LCD + Bringup + LED + Nav2 + Camera + Buzzer + HP)



pc 터미널을 열고. (ros2) 가상화를 하고.
터미널에 
source ./install/setup.bash 
python3 exe_starcraft_fms.py
입력.

(ros2) (ID: 17)john:~/dev_ws/pinky$ source ./install/setup.bash
(ros2) (ID: 17)john:~/dev_ws/pinky$ python3 exe_starcraft_fms.py 

<img width="1408" height="926" alt="exe_starcraft_fms_capture2" src="https://github.com/user-attachments/assets/e76ceac9-4a66-49f5-9b91-c97dcd67fb3f" />

여기서 
1.전부대 하드웨어 on (bringup/Nav/cam) 클릭. --> pi에서 로봇이 시동걸림.
2.rviz2 열기 클릭 --> rviz2 프로그램에서 접속된 scv의 scan topic, map topic, tf topic이 나옴.
3. 자동채굴 fms 교통제어 시작 클릭 --> 미니맵에 자동으로 조정되서 배치된 커맨더센터와 광물을 scv들이 알아서 서로를 회피하며 패트롤 하며 광물 채집
4. 미니맵에서 마우스로 드래그를 해서 scv를 스타크래프트 마냥 선택함 --> 컨트롤키 + 숫자키 1, 2, 3으로 부대지정 가능. 마우스 오른쪽 버튼으로 미니맵 찍어주면 지정된 scv가 그 좌표로 이동함.

<img width="1408" height="926" alt="scv_multi_fms_capture" src="https://github.com/user-attachments/assets/c1d0d8a0-655f-4616-a4de-444a8f13601f" />

pi카메라로 실시간 yolo8로 동맹, 적군을 인식하고, 적군이면 추적해서  제압함.

"enemy dectect"

<img width="1408" height="1052" alt="starcraft_scv_enemy_detect" src="https://github.com/user-attachments/assets/b54fc56a-90c4-42a9-8882-64d67423747a" />

"health bar decrease"

https://github.com/user-attachments/assets/2a2abc2b-ba54-4adc-993e-f5666897e6f6

"SCV mining"




https://github.com/user-attachments/assets/b4f69f41-66b7-4981-929c-9922107650ff


## License & Copyright
Copyright © 2026 김진욱 (Jinuk Kim). All rights reserved.  

All source code, hardware designs, and demonstration media in this repository are the intellectual property of the author. 
Unauthorized reproduction or commercial use is strictly prohibited.

*Note: External characters and visual assets displayed on the robot's LCD are the trademarks and copyrights of their respective owners—including "Jigglypuff (푸린)" (Nintendo / Creatures Inc. / GAME FREAK inc.) and "SCV" from StarCraft (Blizzard Entertainment, Inc.). 
All third-party assets are used strictly for non-commercial, personal portfolio purposes.*

Contact: fryders.warth [at] gmail [dat] com




