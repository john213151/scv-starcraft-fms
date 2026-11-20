# scv-starcraft-fms


https://github.com/user-attachments/assets/538afc8a-7f48-4f1b-809c-077d4a05f398





## 📁 프로젝트 구조 (Directory Structure)

```text
.
├── pi/
│   ├── must_add_in_pi/
│   │   ├── origin_file/
│   │   │   ├── bringup_launch.xml
│   │   │   ├── bringup_robot.launch.xml
│   │   │   └── nav2_params.yaml
│   │   └── revision_file/
│   │       ├── bringup_launch.xml
│   │       ├── bringup_robot.launch.xml
│   │       └── nav2_params.yaml
│   └── pi_receiver_starcraft.py
├── user/
│   ├── exe.py
│   ├── exe2.py
│   ├── exe3.py
│   ├── exe4.py
│   ├── exe5.py
│   ├── exe6.py
│   ├── exe7.py
│   ├── exe8.py
│   ├── exe9.py
│   ├── exe_starcraft_fms.py
│   ├── flask_clien.py
│   ├── multi_scv.rviz
│   ├── my_map.pgm
│   ├── my_map.yaml
│   ├── pinky_911_led.py
│   ├── pinky_911_led2.py
│   ├── pinky_buzzer.ipynb
│   ├── pinky_controll.ipynb
│   ├── pinky_map1.pgm
│   ├── pinky_map1.yaml
│   ├── pinky_tsm.py
│   ├── play_gif.py
│   ├── police_map.pgm
│   ├── police_map.yaml
│   ├── police_map3.pgm
│   ├── police_map3.yaml
│   ├── police_map4.pgm
│   ├── police_map4.yaml
│   ├── police_map5.pgm
│   ├── police_map5.yaml
│   ├── project_map1.pgm
│   ├── project_map1.yaml
│   ├── pyinky_jupyter.ipynb
│   ├── scv_fms.rviz
│   ├── use_sim_time:=true
│   └── yolov8n.pt
└── README.md
```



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
