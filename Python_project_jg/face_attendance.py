import streamlit as st
from streamlit_option_menu import option_menu
import cv2
import os
import csv
from datetime import datetime
import pandas as pd

# ------------------------------------------------
# Setup folders and files
# ------------------------------------------------
if not os.path.exists("faces"):
    os.makedirs("faces")

if not os.path.exists("attendance.csv"):
    with open("attendance.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["User ID", "Time", "Date"])  # header


# ------------------------------------------------
# Compare faces using ORB
# ------------------------------------------------
def compare_faces(img1, img2):
    orb = cv2.ORB_create()

    k1, d1 = orb.detectAndCompute(img1, None)
    k2, d2 = orb.detectAndCompute(img2, None)

    if d1 is None or d2 is None:
        return 0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(d1, d2)

    good_matches = len([m for m in matches if m.distance < 50])
    return good_matches


# ------------------------------------------------
# Register user (capture 20 face images)
# ------------------------------------------------
def register_user_backend(user_id, name):
    user_folder = f"faces/{user_id}"

    if not os.path.exists(user_folder):
        os.makedirs(user_folder)

    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
                                         "haarcascade_frontalface_default.xml")
    count = 0

    st.info("Camera opened. Press Q to stop capturing.")

    while count < 20:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            face_img = gray[y:y + h, x:x + w]
            cv2.imwrite(f"{user_folder}/{count}.jpg", face_img)

        cv2.imshow("Registering Face (Press Q to exit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return f"Successfully registered {name} (ID: {user_id})"


# ------------------------------------------------
# Mark attendance
# ------------------------------------------------
def mark_attendance(user_id):
    now = datetime.now()
    t = now.strftime("%H:%M:%S")
    d = now.strftime("%d-%m-%Y")

    with open("attendance.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([user_id, t, d])


# ------------------------------------------------
# Attendance via Camera
# ------------------------------------------------
def start_attendance_backend():
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
                                         "haarcascade_frontalface_default.xml")

    marked = set()  # store all detected users

    st.info("Camera opened. Press Q to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            live_face = gray[y:y + h, x:x + w]

            best_match = None
            best_score = 0

            # Compare with all saved faces
            for user_id in os.listdir("faces"):
                user_folder = f"faces/{user_id}"
                for img_name in os.listdir(user_folder):
                    saved_img = cv2.imread(f"{user_folder}/{img_name}", 0)
                    if saved_img is None:
                        continue

                    score = compare_faces(live_face, saved_img)
                    if score > best_score:
                        best_score = score
                        best_match = user_id

            # Threshold check
            if best_score > 20:
                if best_match not in marked:
                    mark_attendance(best_match)
                    marked.add(best_match)

        cv2.imshow("Attendance System (Press Q to exit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(marked) == 0:
        return "No users detected"
    else:
        return ", ".join(marked)  # show all detected users


# ------------------------------------------------
# STREAMLIT UI
# ------------------------------------------------
st.set_page_config(page_title="Face Attendance System", layout="wide")
st.title("📸 Face Recognition Attendance System")

with st.sidebar:
    menu = option_menu(
    "Navigation",
    ["Home", "Register User", "Take Attendance", "View Attendance"], icons = ["house", "unlock", "camera", "bar-chart"]
)

# HOME
if menu == "Home":
    st.header("Welcome to the Face Attendance System")
    st.write("""
    ✔ Register users  
    ✔ Take attendance  
    ✔ View attendance   
    """)

# REGISTER USER
elif menu == "Register User":
    st.header("Register New User")

    user_id = st.text_input("User ID")
    name = st.text_input("Name")

    if st.button("Register User"):
        if user_id == "" or name == "":
            st.error("Please enter both User ID and Name.")
        else:
            msg = register_user_backend(user_id, name)
            st.success(msg)

# TAKE ATTENDANCE
elif menu == "Take Attendance":
    st.header("Start Attendance System")

    if st.button("Start Camera"):
        users = start_attendance_backend()
        st.success(f"Detected users in this session: {users}")

# VIEW ATTENDANCE
elif menu == "View Attendance":
    st.header("Attendance Records")

    if os.path.exists("attendance.csv"):
        df = pd.read_csv("attendance.csv")
        st.dataframe(df)
    else:
        st.warning("No attendance data found.")
