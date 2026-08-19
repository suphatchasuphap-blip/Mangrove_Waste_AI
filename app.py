import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import json
import hashlib

from PIL import Image
from datetime import datetime, timezone, timedelta


# =====================================================
# ตั้งค่าหน้าแอป
# =====================================================

st.set_page_config(
    page_title="Mangrove Waste AI - Trat",
    page_icon="🌿",
    layout="centered"
)


# =====================================================
# ค่าพื้นฐาน
# =====================================================

MODEL_PATH = "models/waste_classifier.keras"
CLASS_PATH = "models/class_names.json"

IMG_SIZE = (224, 224)


# =====================================================
# โหลดโมเดล
# =====================================================

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        MODEL_PATH
    )


model = load_model()


# =====================================================
# โหลดชื่อประเภทขยะ
# =====================================================

with open(
    CLASS_PATH,
    "r",
    encoding="utf-8"
) as file:

    class_names = json.load(file)


# =====================================================
# สร้าง Session State สำหรับประวัติ
# =====================================================

if "history" not in st.session_state:

    st.session_state.history = []


if "last_saved_hash" not in st.session_state:

    st.session_state.last_saved_hash = None


# =====================================================
# ฟังก์ชันเตรียมภาพ
# =====================================================

def prepare_image(image):

    image = image.convert("RGB")

    image = image.resize(
        IMG_SIZE
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =====================================================
# เวลาไทย
# =====================================================

def get_thai_time():

    thai_timezone = timezone(
        timedelta(hours=7)
    )

    return datetime.now(
        thai_timezone
    )


# =====================================================
# GPS Component
# =====================================================

GPS_HTML = """
<div id="gps-status">
    กำลังตรวจสอบตำแหน่ง...
</div>
"""


GPS_CSS = """
#gps-status {
    padding: 10px;
    border-radius: 8px;
    background-color: #eef7f3;
    font-size: 14px;
}
"""


GPS_JS = """
export default function(component) {

    const {
        setStateValue,
        parentElement,
        data
    } = component;

    const status =
        parentElement.querySelector("#gps-status");


    if (data.location) {

        status.innerText =
            "✅ รับตำแหน่ง GPS เรียบร้อยแล้ว";

        return;
    }


    if (!navigator.geolocation) {

        status.innerText =
            "❌ อุปกรณ์ไม่รองรับการระบุตำแหน่ง";

        setStateValue(
            "error",
            "Geolocation is not supported"
        );

        return;
    }


    status.innerText =
        "📍 กำลังขอตำแหน่ง GPS กรุณาอนุญาต Location";


    navigator.geolocation.getCurrentPosition(

        function(position) {

            const location = {

                latitude:
                    position.coords.latitude,

                longitude:
                    position.coords.longitude,

                accuracy:
                    position.coords.accuracy,

                timestamp:
                    position.timestamp
            };


            setStateValue(
                "location",
                location
            );


            status.innerText =
                "✅ รับตำแหน่ง GPS สำเร็จ";
        },


        function(error) {

            status.innerText =
                "❌ ไม่สามารถรับตำแหน่ง GPS ได้";

            setStateValue(
                "error",
                error.message
            );
        },


        {
            enableHighAccuracy: true,
            timeout: 15000,
            maximumAge: 0
        }

    );
}
"""


gps_component = st.components.v2.component(

    name="automatic_gps",

    html=GPS_HTML,

    css=GPS_CSS,

    js=GPS_JS
)


# =====================================================
# หัวข้อแอป
# =====================================================

st.title(
    "🌿 Mangrove Waste AI – Trat"
)

st.subheader(
    "ระบบจำแนกประเภทขยะในพื้นที่ป่าชายเลนจังหวัดตราด"
)

st.write(
    "ถ่ายภาพขยะ วิเคราะห์ประเภทด้วย EfficientNetB0 "
    "และบันทึกตำแหน่ง GPS โดยอัตโนมัติ"
)

st.divider()


# =====================================================
# ประเภทขยะที่ระบบจำแนกได้
# =====================================================

with st.expander(
    "ดูประเภทขยะที่ระบบสามารถจำแนกได้"
):

    for name in class_names:

        st.write(
            "•",
            name
        )


# =====================================================
# เลือกวิธีนำเข้าภาพ
# =====================================================

st.subheader(
    "📷 ถ่ายหรืออัปโหลดภาพขยะ"
)

input_method = st.radio(

    "เลือกวิธีนำเข้าภาพ",

    [
        "ถ่ายภาพจากกล้อง",
        "อัปโหลดภาพ"
    ],

    horizontal=True
)


uploaded_file = None


# =====================================================
# กล้อง
# =====================================================

if input_method == "ถ่ายภาพจากกล้อง":

    uploaded_file = st.camera_input(
        "📸 ถ่ายภาพขยะ"
    )


# =====================================================
# Upload
# =====================================================

else:

    uploaded_file = st.file_uploader(

        "เลือกภาพขยะ",

        type=[
            "jpg",
            "jpeg",
            "png"
        ]
    )


# =====================================================
# เมื่อมีภาพ
# =====================================================

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()


    # รหัสภาพ
    image_hash = hashlib.md5(
        image_bytes
    ).hexdigest()


    # ตรวจว่าเป็นภาพใหม่หรือไม่
    if st.session_state.get(
        "last_image_hash"
    ) != image_hash:

        st.session_state[
            "last_image_hash"
        ] = image_hash


        # ล้าง GPS ของภาพเก่า
        if "gps_capture" in st.session_state:

            del st.session_state[
                "gps_capture"
            ]


    image = Image.open(
        uploaded_file
    )


    st.image(
        image,
        caption="ภาพที่นำเข้าสู่ระบบ",
        width=400
    )


    st.success(
        "รับภาพเรียบร้อยแล้ว"
    )


    # =================================================
    # GPS
    # =================================================

    st.subheader(
        "📍 ตำแหน่งที่ถ่ายภาพ"
    )


    gps_state = st.session_state.get(
        "gps_capture",
        {}
    )


    old_location = gps_state.get(
        "location"
    )


    old_error = gps_state.get(
        "error"
    )


    gps_result = gps_component(

        data={
            "location": old_location,
            "error": old_error
        },

        default={
            "location": old_location,
            "error": old_error
        },

        key="gps_capture",

        on_location_change=lambda: None,

        on_error_change=lambda: None
    )


    location = gps_result.location

    gps_error = gps_result.error


    # =================================================
    # เมื่อได้ GPS
    # =================================================

    if location:

        latitude = location[
            "latitude"
        ]

        longitude = location[
            "longitude"
        ]

        accuracy = location[
            "accuracy"
        ]


        st.success(
            "ได้รับตำแหน่ง GPS แล้ว"
        )


        gps_col1, gps_col2 = st.columns(
            2
        )


        with gps_col1:

            st.metric(
                "Latitude",
                f"{latitude:.6f}"
            )


        with gps_col2:

            st.metric(
                "Longitude",
                f"{longitude:.6f}"
            )


        st.write(
            f"ความคลาดเคลื่อนโดยประมาณ: "
            f"{accuracy:.1f} เมตร"
        )


        # =================================================
        # แผนที่
        # =================================================

        map_data = pd.DataFrame({

            "lat": [
                latitude
            ],

            "lon": [
                longitude
            ]
        })


        st.map(
            map_data,
            zoom=16
        )


        st.divider()


        # =================================================
        # วิเคราะห์ภาพอัตโนมัติ
        # =================================================

        st.subheader(
            "🤖 ผลการวิเคราะห์"
        )


        with st.spinner(
            "กำลังวิเคราะห์ประเภทขยะ..."
        ):

            image_array = prepare_image(
                image
            )


            predictions = model.predict(
                image_array,
                verbose=0
            )


            probabilities = predictions[
                0
            ]


            predicted_index = np.argmax(
                probabilities
            )


            predicted_class = class_names[
                predicted_index
            ]


            confidence = probabilities[
                predicted_index
            ]


        # =================================================
        # แสดงผล
        # =================================================

        result_col1, result_col2 = st.columns(
            2
        )


        with result_col1:

            st.metric(
                "ประเภทขยะ",
                predicted_class
            )


        with result_col2:

            st.metric(
                "ค่าความเชื่อมั่น",
                f"{confidence * 100:.2f}%"
            )


        # =================================================
        # Confidence
        # =================================================

        if confidence >= 0.80:

            st.success(
                "ระบบมีความเชื่อมั่นสูง"
            )

        elif confidence >= 0.60:

            st.info(
                "ระบบมีความเชื่อมั่นระดับปานกลาง"
            )

        else:

            st.warning(
                "ค่าความเชื่อมั่นค่อนข้างต่ำ "
                "ควรถ่ายภาพใหม่หรือเพิ่มข้อมูลสำหรับฝึกโมเดล"
            )


        # =================================================
        # วันและเวลา
        # =================================================

        current_time = get_thai_time()

        date_text = current_time.strftime(
            "%d/%m/%Y"
        )

        time_text = current_time.strftime(
            "%H:%M:%S"
        )


        st.write(
            "### 🕒 วันและเวลาที่ตรวจพบ"
        )

        st.write(
            f"วันที่: {date_text}"
        )

        st.write(
            f"เวลา: {time_text} น."
        )


        # =================================================
        # กราฟ Probability
        # =================================================

        st.write(
            "### 📊 ความน่าจะเป็นของแต่ละประเภท"
        )


        result = {}


        for i in range(
            len(class_names)
        ):

            result[
                class_names[i]
            ] = float(
                probabilities[i]
            )


        st.bar_chart(
            result
        )


        # =================================================
        # รายละเอียด
        # =================================================

        st.write(
            "### รายละเอียดผลการทำนาย"
        )


        sorted_results = sorted(

            result.items(),

            key=lambda x: x[1],

            reverse=True
        )


        for name, probability in sorted_results:

            st.write(

                f"{name}: "
                f"{probability * 100:.2f}%"
            )


        # =================================================
        # บันทึกประวัติ
        # =================================================

        if (
            st.session_state.last_saved_hash
            != image_hash
        ):

            record = {

                "วันที่":
                    date_text,

                "เวลา":
                    time_text,

                "ประเภทขยะ":
                    predicted_class,

                "ความเชื่อมั่น (%)":
                    round(
                        float(
                            confidence * 100
                        ),
                        2
                    ),

                "Latitude":
                    round(
                        float(latitude),
                        6
                    ),

                "Longitude":
                    round(
                        float(longitude),
                        6
                    ),

                "ความคลาดเคลื่อน GPS (เมตร)":
                    round(
                        float(accuracy),
                        1
                    )
            }


            st.session_state.history.append(
                record
            )


            st.session_state.last_saved_hash = (
                image_hash
            )


            st.success(
                "💾 บันทึกข้อมูลการตรวจพบเรียบร้อยแล้ว"
            )


    # =================================================
    # GPS Error
    # =================================================

    elif gps_error:

        st.error(
            "ไม่สามารถรับตำแหน่ง GPS ได้"
        )

        st.write(
            gps_error
        )

        st.info(
            "กรุณาเปิด Location และอนุญาตให้ Browser "
            "เข้าถึงตำแหน่ง แล้วลองใหม่"
        )


    else:

        st.info(
            "กำลังรอข้อมูลตำแหน่ง GPS..."
        )


# =====================================================
# ประวัติการตรวจพบ
# =====================================================

st.divider()

st.subheader(
    "📋 ประวัติการตรวจพบขยะ"
)


if len(
    st.session_state.history
) == 0:

    st.info(
        "ยังไม่มีข้อมูลการตรวจพบ"
    )


else:

    history_df = pd.DataFrame(
        st.session_state.history
    )


    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )


    # =================================================
    # ดาวน์โหลด CSV
    # =================================================

    csv_data = history_df.to_csv(
        index=False
    ).encode(
        "utf-8-sig"
    )


    st.download_button(

        label=
        "📥 ดาวน์โหลดข้อมูลเป็น CSV",

        data=
        csv_data,

        file_name=
        "mangrove_waste_history.csv",

        mime=
        "text/csv",

        use_container_width=True
    )


    # =================================================
    # ล้างประวัติ
    # =================================================

    if st.button(
        "🗑️ ล้างประวัติ"
    ):

        st.session_state.history = []

        st.session_state.last_saved_hash = None

        st.rerun()


# =====================================================
# Footer
# =====================================================

st.divider()

st.caption(
    "ต้นแบบระบบจำแนกประเภทขยะ "
    "ในพื้นที่ป่าชายเลนจังหวัดตราด "
    "ด้วยเทคนิค Transfer Learning"
)