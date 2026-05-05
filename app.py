import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import random
from datetime import datetime

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Emergency AI System", layout="wide")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
/* Background */
body {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: white;
}

/* Glass cards */
.glass {
    background: rgba(255,255,255,0.08);
    padding: 20px;
    border-radius: 15px;
    backdrop-filter: blur(10px);
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, #06b6d4, #3b82f6);
    color: white;
    border-radius: 8px;
    padding: 8px 20px;
    border: none;
}

/* Titles */
.title {
    font-size: 38px;
    font-weight: bold;
}

/* Subtitle */
.subtitle {
    color: #94a3b8;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION ----------------
if "users" not in st.session_state:
    st.session_state.users = {}

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "logs" not in st.session_state:
    st.session_state.logs = []

if "patients_today" not in st.session_state:
    st.session_state.patients_today = 0

# ---------------- LOGIN / REGISTER ----------------
if not st.session_state.logged_in:

    st.markdown('<div class="title">🚑 Emergency Response AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Smart ambulance priority system</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("🔐 Login")

        amb_no = st.text_input("Ambulance ID")

        if st.button("Login"):
            if amb_no in st.session_state.users:
                st.session_state.logged_in = True
                st.session_state.current_user = amb_no
                st.rerun()
            else:
                st.error("Not registered")

        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("📝 Register")

        name = st.text_input("Driver Name")
        amb_no = st.text_input("New Ambulance ID")

        if st.button("Register"):
            if amb_no:
                st.session_state.users[amb_no] = name
                st.success("Registered Successfully")
            else:
                st.error("Enter details")

        st.markdown('</div>', unsafe_allow_html=True)

    st.stop()

# ---------------- LOAD MODEL ----------------
model = YOLO("yolov8n.pt")

# ---------------- SIDEBAR ----------------
st.sidebar.markdown("## 🚑 Menu")

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()

page = st.sidebar.radio("", [
    "Dashboard",
    "Detection",
    "Tracking",
    "Traffic",
    "Logs"
])

# ---------------- DASHBOARD ----------------
if page == "Dashboard":

    st.markdown('<div class="title">Dashboard</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.markdown(f'<div class="glass">🚑 Ambulance<br><h2>{st.session_state.current_user}</h2></div>', unsafe_allow_html=True)
    col2.markdown(f'<div class="glass">🧠 Patients Today<br><h2>{st.session_state.patients_today}</h2></div>', unsafe_allow_html=True)
    col3.markdown(f'<div class="glass">🚦 Alerts<br><h2>{len(st.session_state.logs)}</h2></div>', unsafe_allow_html=True)

    st.markdown("### 🏥 Nearby Hospitals")
    st.markdown('<div class="glass">Apollo • Fortis • Manipal • AIIMS</div>', unsafe_allow_html=True)

# ---------------- DETECTION ----------------
elif page == "Detection":

    st.markdown('<div class="title">Patient Detection</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload Image")

    if uploaded_file:

        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)

        results = model(img)

        patient_detected = False

        for r in results:
            for box in r.boxes:

                cls = int(box.cls[0])
                conf = float(box.conf[0])

                if cls == 0 and conf > 0.25:

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    width = x2 - x1
                    height = y2 - y1
                    ratio = width / height

                    if ratio > 1.05:
                        label = "Patient"
                        color = (0,255,0)
                        patient_detected = True
                    else:
                        label = "Person"
                        color = (255,0,0)

                    cv2.rectangle(img,(x1,y1),(x2,y2),color,2)
                    cv2.putText(img,label,(x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        st.image(img, use_container_width=True)

        if patient_detected:
            st.success("🚑 Emergency Priority Granted")

            st.session_state.patients_today += 1

            st.session_state.logs.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "status": "Patient detected"
            })
        else:
            st.warning("No patient detected")

# ---------------- TRACKING ----------------
elif page == "Tracking":

    st.markdown('<div class="title">Live Tracking</div>', unsafe_allow_html=True)

    lat = 12.97 + random.uniform(-0.01, 0.01)
    lon = 77.59 + random.uniform(-0.01, 0.01)

    st.map({"lat":[lat], "lon":[lon]})

# ---------------- TRAFFIC ----------------
elif page == "Traffic":

    st.markdown('<div class="title">Traffic Control</div>', unsafe_allow_html=True)

    if st.button("Send Priority Signal"):
        st.success("Signal turned GREEN")

        st.session_state.logs.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "status": "Traffic cleared"
        })

# ---------------- LOGS ----------------
elif page == "Logs":

    st.markdown('<div class="title">System Logs</div>', unsafe_allow_html=True)

    for log in st.session_state.logs[::-1]:
        st.write(log)