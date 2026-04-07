# face-attendance-system

Face attendance system using face recognition with Python !

## New Features in PyQt6 App

- Continuous auto attendance: user only needs to hold face in front of camera.
- Auto check-in/check-out based on current status.
- User workflow:
  - register face
  - check-in
  - check-out
  - view personal attendance history
- Admin workflow:
  - CRUD users (list / rename / delete)
  - view attendance history and report/statistics
  - create/update users by:
    - Cách 1: upload multiple images (5-10 images)
    - Cách 2: upload one video (5-10 seconds)
    - Cách 3: capture directly from camera (registration)
- Abnormal handling:
  - spoofing blocked
  - duplicate check-in blocked
  - checkout without check-in blocked
  - checkout too fast blocked
  - multiple faces in frame logged as anomaly

## Time Controls (Code Notes)

In `main_pyqt6.py`, edit these constants in class `App` to control check-in/check-out timing:

- `AUTO_CHECKIN_DWELL_SECONDS`
- `AUTO_CHECKOUT_DWELL_SECONDS`
- `AUTO_PERSON_COOLDOWN_SECONDS`
- `AUTO_RECOG_INTERVAL_MS`
- `MIN_WORK_SESSION_MINUTES`
- `UNKNOWN_ALERT_COOLDOWN_SEC`

Anomaly records are appended to `log.txt` with prefix `ANOMALY:` and shown in Admin panel tab `Bất thường (Anomalies)`.

## Face attendance software

<p align="center">
<a href="https://www.youtube.com/watch?v=z_dbnYHAQYg">
    <img width="600" src="https://utils-computervisiondeveloper.s3.amazonaws.com/thumbnails/with_play_button/face_attendance.jpg" alt="Watch the video">
    </br>Watch on YouTube: Face attendance system with Python and face recognition !
</a>
</p>

## Spoofing feature

<p align="center">
<a href="https://www.youtube.com/watch?v=_KvtVk8Gk1A">
    <img width="600" src="https://utils-computervisiondeveloper.s3.amazonaws.com/thumbnails/with_play_button/face_attendance_spoofing.jpg" alt="Watch the video">
    </br>Watch on YouTube: Face attendance system with liveness detection !
</a>
</p>

## execution

- Python 3.8

### windows

In Windows, you will need to do a couple of additional steps before starting with this tutorial:

- Follow the instructions described in this video https://www.youtube.com/watch?v=oTv7HB6CRpQ
- Install the packages in requirements_windows.txt.

### linux, mac

- Install the packages in requirements.txt

## spoofing feature

    git clone https://github.com/computervisioneng/Silent-Face-Anti-Spoofing.git
    pip install -r Silent-Face-Anti-Spoofing/requirements.txt

Remember to add the Silent-Face-Anti-Spoofing directory to your **PYTHONPATH**.

## web app

Face attendance + face recognition web app with React and Python!

<p align="center">
<a href="https://www.youtube.com/watch?v=yWmW5uEtNws">
    <img width="600" src="https://utils-computervisiondeveloper.s3.amazonaws.com/thumbnails/with_play_button/face_attendance_web_app_react_python.jpg" alt="Watch the video">
    </br>Watch on YouTube: Face attendance + face recognition web app with React and Python !
</a>
</p>

The code for this project is available [here](https://github.com/computervisiondeveloper/face-attendance-web-app-react-python).
