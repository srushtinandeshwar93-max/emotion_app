
import streamlit as st
import numpy as np
import cv2
import librosa
import tempfile
import os
import tensorflow as tf
from tensorflow.keras import layers, models, Input

st.set_page_config(
    page_title="Stress & Depression Detection",
    page_icon="🧠", layout="wide"
)

st.markdown("""
<style>
.main-header{text-align:center;padding:20px;
background:linear-gradient(90deg,#1a1a2e,#16213e);
color:white;border-radius:10px;margin-bottom:20px;}
.result-normal    {background:#e8f5e9;color:#1b5e20;padding:15px;border-radius:8px;text-align:center;font-size:22px;font-weight:bold;}
.result-mild      {background:#fff9c4;color:#f57f17;padding:15px;border-radius:8px;text-align:center;font-size:22px;font-weight:bold;}
.result-moderate  {background:#fff3e0;color:#e65100;padding:15px;border-radius:8px;text-align:center;font-size:22px;font-weight:bold;}
.result-stress    {background:#ffebee;color:#b71c1c;padding:15px;border-radius:8px;text-align:center;font-size:22px;font-weight:bold;}
.result-depression{background:#e3f2fd;color:#0d47a1;padding:15px;border-radius:8px;text-align:center;font-size:22px;font-weight:bold;}
.result-both      {background:#f3e5f5;color:#4a148c;padding:15px;border-radius:8px;text-align:center;font-size:22px;font-weight:bold;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
<h1>🧠 Intelligent Multimodal Stress & Depression Detection</h1>
<p>CNN (FER-2013) + LSTM (RAVDESS) + Explainable AI (XAI)</p>
</div>
""", unsafe_allow_html=True)

EMOTIONS         = ["angry","disgust","fear","happy",
                    "neutral","sad","surprise"]
RAVDESS_EMOTIONS = ["neutral","calm","happy","sad",
                    "angry","fearful","disgust","surprised"]
FACE_STRESS_IDX       = [0,2]
FACE_DEPRESSION_IDX   = [5,4]
SPEECH_STRESS_IDX     = [4,5]
SPEECH_DEPRESSION_IDX = [3,0,1]
IMG_SIZE = 48


def build_speech_model_no_lambda(input_shape, num_classes=8):
    inputs = Input(shape=input_shape)

    x = layers.LSTM(256, return_sequences=True)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.LSTM(128, return_sequences=True)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

@st.cache_resource
def load_models():
    # Load face model
    try:
        face = tf.keras.models.load_model("face_model_new.keras")
    except Exception:
        face = tf.keras.models.load_model(
            "face_model_final.h5",
            compile=False)
        face.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"])

    # Load speech model
    try:
        speech = tf.keras.models.load_model("speech_model_new.keras")
    except Exception:
        try:
            import keras
            keras.config.enable_unsafe_deserialization()
            speech = tf.keras.models.load_model(
                "speech_model_final.h5",
                compile=False)
            speech.compile(
                optimizer="adam",
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"])
        except Exception:
            speech = build_speech_model_no_lambda((128, 74), 8)
            speech.load_weights(
                "speech_model_final.h5",
                by_name=True,
                skip_mismatch=True)
            speech.compile(
                optimizer="adam",
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"])

    return face, speech

face_model, speech_model = load_models()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml")

def preprocess_face(image):
    gray  = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.05,
        minNeighbors=3, minSize=(20,20))
    annotated = image.copy()
    if len(faces) > 0:
        x,y,fw,fh = max(faces,key=lambda f:f[2]*f[3])
        x1=max(0,x-int(fw*0.1))
        y1=max(0,y-int(fh*0.1))
        x2=min(gray.shape[1],x+fw+int(fw*0.1))
        y2=min(gray.shape[0],y+fh+int(fh*0.1))
        crop=gray[y1:y2,x1:x2]
        cv2.rectangle(annotated,(x1,y1),(x2,y2),(0,255,0),2)
        detected=True
    else:
        h,w=gray.shape; m=min(h,w)//5
        crop=gray[m:h-m,m:w-m]; detected=False
    crop=cv2.resize(crop,(IMG_SIZE,IMG_SIZE))
    crop=cv2.filter2D(crop,-1,
        np.array([[0,-1,0],[-1,5,-1],[0,-1,0]]))
    crop=cv2.fastNlMeansDenoising(crop,h=10)
    clahe=cv2.createCLAHE(clipLimit=3.0,tileGridSize=(8,8))
    crop=clahe.apply(crop)
    crop=crop.astype("float32")/255.0
    return crop.reshape(1,IMG_SIZE,IMG_SIZE,1),detected,annotated

def extract_speech(audio_path, max_len=128):
    y_a,sr=librosa.load(audio_path,sr=22050,duration=5.0)
    y_a,_=librosa.effects.trim(y_a,top_db=20)
    if len(y_a)<22050: y_a=np.pad(y_a,(0,22050-len(y_a)))
    def pad(feat,l=max_len):
        if feat.shape[1]<l:
            feat=np.pad(feat,((0,0),(0,l-feat.shape[1])))
        return feat[:,:l]
    combined=np.vstack([
        pad(librosa.feature.mfcc(
            y=y_a,sr=sr,n_mfcc=40,
            n_fft=512,hop_length=256)),
        pad(librosa.feature.chroma_stft(
            y=y_a,sr=sr,hop_length=256)),
        pad(librosa.feature.zero_crossing_rate(
            y_a,hop_length=256)),
        pad(librosa.feature.rms(y=y_a,hop_length=256)),
        pad(librosa.power_to_db(
            librosa.feature.melspectrogram(
                y=y_a,sr=sr,n_mels=20,
                hop_length=256),ref=np.max))
    ])
    return combined.T.reshape(1,128,74)

def get_condition(stress,depression):
    if   stress>=0.5 and depression>=0.5:
        return "🟣 Stress + Depression","both"
    elif stress>=0.5:
        return "🔴 Stress Detected","stress"
    elif depression>=0.5:
        return "🔵 Depression Risk","depression"
    elif stress>=0.3 and depression>=0.3:
        return "🟠 Moderate Risk","moderate"
    elif stress>=0.3:
        return "🟡 Mild Stress","mild"
    elif depression>=0.3:
        return "🟡 Mild Depression","mild"
    else:
        return "🟢 Normal","normal"

def show_results(f_probs,f_emo,f_conf,
                 f_stress,f_depress,annotated,
                 s_probs,s_emo,s_stress,s_depress):
    import pandas as pd
    fused_s=0.5*f_stress+0.5*s_stress
    fused_d=0.5*f_depress+0.5*s_depress
    condition,css=get_condition(fused_s,fused_d)
    st.markdown(
        f'''<div class="result-{css}">
        {condition}</div>''',
        unsafe_allow_html=True)
    c1,c2=st.columns(2)
    with c1:
        st.metric("🔴 Stress",f"{fused_s:.3f}",
            "High" if fused_s>=0.5 else "Normal")
    with c2:
        st.metric("🔵 Depression",f"{fused_d:.3f}",
            "High" if fused_d>=0.5 else "Normal")
    st.markdown("**Stress Level**")
    st.progress(float(min(fused_s,1.0)))
    st.markdown("**Depression Level**")
    st.progress(float(min(fused_d,1.0)))
    if annotated is not None:
        st.image(annotated,
            caption=f"Face: {f_emo} ({f_conf:.0%})",
            use_column_width=True)
    if f_probs is not None:
        st.markdown("**😐 Face Emotion Probabilities**")
        df=pd.DataFrame({
            "Emotion":EMOTIONS,
            "Probability":[round(p*100,1) for p in f_probs]
        })
        st.bar_chart(df.set_index("Emotion"))
    if s_probs is not None:
        st.markdown("**🎙️ Speech Emotion Probabilities**")
        df2=pd.DataFrame({
            "Emotion":RAVDESS_EMOTIONS,
            "Probability":[round(p*100,1) for p in s_probs]
        })
        st.bar_chart(df2.set_index("Emotion"))
    with st.expander("📋 Detailed Scores"):
        d1,d2=st.columns(2)
        with d1:
            st.write("**Face**")
            st.write(f"Emotion    : {f_emo} ({f_conf:.0%})")
            st.write(f"Stress     : {f_stress:.4f}")
            st.write(f"Depression : {f_depress:.4f}")
        with d2:
            st.write("**Speech**")
            st.write(f"Emotion    : {s_emo}")
            st.write(f"Stress     : {s_stress:.4f}")
            st.write(f"Depression : {s_depress:.4f}")

with st.sidebar:
    st.markdown("## 📋 About")
    st.info("""
    Detects stress and depression using:
    - 😐 Face → CNN (FER-2013)
    - 🎙️ Speech → LSTM (RAVDESS)
    - 🤖 XAI Explainability
    """)
    st.markdown("## 🔍 Levels")
    st.markdown("""
    🟢 Normal
    🟡 Mild Stress/Depression
    🟠 Moderate Risk
    🔴 Stress Detected
    🔵 Depression Risk
    🟣 Stress + Depression
    """)
    st.warning("Research only — not clinical tool")

tab1,tab2=st.tabs(["📷 Webcam","📁 Upload"])

with tab1:
    st.markdown("### 📷 Webcam + Audio")
    c1,c2=st.columns([1,1])
    with c1:
        wimg=st.camera_input("Step 1: Take photo")
        waud=st.file_uploader("Step 2: Upload audio",
            type=["wav","mp3","ogg"],key="wa")
        if waud: st.audio(waud)
        b1=st.button("🔍 Detect",type="primary",
            use_container_width=True,key="b1")
    with c2:
        st.markdown("### 📊 Results")
        if b1:
            if wimg is None:
                st.error("Take a photo first!")
            else:
                with st.spinner("Analysing..."):
                    fb=np.asarray(bytearray(wimg.read()),
                        dtype=np.uint8)
                    img=cv2.cvtColor(
                        cv2.imdecode(fb,cv2.IMREAD_COLOR),
                        cv2.COLOR_BGR2RGB)
                    fi,det,ann=preprocess_face(img.copy())
                    fp=face_model.predict(fi,verbose=0)[0]
                    fe=EMOTIONS[np.argmax(fp)]
                    fc=fp[np.argmax(fp)]
                    fs=float(fp[FACE_STRESS_IDX].sum())
                    fd=float(fp[FACE_DEPRESSION_IDX].sum())
                    cv2.putText(ann,f"{fe} {fc:.0%}",
                        (10,35),cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,(0,255,0),2)
                    sp=None; se="No audio"
                    ss=0.0; sd=0.0
                    if waud:
                        with tempfile.NamedTemporaryFile(
                            delete=False,suffix=".wav") as t:
                            t.write(waud.read()); tp=t.name
                        try:
                            spp=speech_model.predict(
                                extract_speech(tp),verbose=0)[0]
                            sp=spp
                            se=RAVDESS_EMOTIONS[np.argmax(spp)]
                            ss=float(spp[SPEECH_STRESS_IDX].sum())
                            sd=float(spp[SPEECH_DEPRESSION_IDX].sum())
                            os.unlink(tp)
                        except Exception as e:
                            st.error(f"Audio error: {e}")
                    show_results(fp,fe,fc,fs,fd,ann,sp,se,ss,sd)
        else:
            st.info("Take photo and click Detect")

with tab2:
    st.markdown("### 📁 Upload Image + Audio")
    c3,c4=st.columns([1,1])
    with c3:
        uimg=st.file_uploader("Step 1: Upload image",
            type=["jpg","jpeg","png"],key="ui")
        if uimg:
            fb=np.asarray(bytearray(uimg.read()),
                dtype=np.uint8)
            st.image(cv2.cvtColor(
                cv2.imdecode(fb,cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB),use_column_width=True)
        uaud=st.file_uploader("Step 2: Upload audio",
            type=["wav","mp3","ogg"],key="ua")
        if uaud: st.audio(uaud)
        b2=st.button("🔍 Detect",type="primary",
            use_container_width=True,key="b2")
    with c4:
        st.markdown("### 📊 Results")
        if b2:
            if uimg is None:
                st.error("Upload an image first!")
            else:
                with st.spinner("Analysing..."):
                    uimg.seek(0)
                    fb=np.asarray(bytearray(uimg.read()),
                        dtype=np.uint8)
                    img=cv2.cvtColor(
                        cv2.imdecode(fb,cv2.IMREAD_COLOR),
                        cv2.COLOR_BGR2RGB)
                    fi,det,ann=preprocess_face(img.copy())
                    fp=face_model.predict(fi,verbose=0)[0]
                    fe=EMOTIONS[np.argmax(fp)]
                    fc=fp[np.argmax(fp)]
                    fs=float(fp[FACE_STRESS_IDX].sum())
                    fd=float(fp[FACE_DEPRESSION_IDX].sum())
                    cv2.putText(ann,f"{fe} {fc:.0%}",
                        (10,35),cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,(0,255,0),2)
                    sp=None; se="No audio"
                    ss=0.0; sd=0.0
                    if uaud:
                        with tempfile.NamedTemporaryFile(
                            delete=False,suffix=".wav") as t:
                            t.write(uaud.read()); tp=t.name
                        try:
                            spp=speech_model.predict(
                                extract_speech(tp),verbose=0)[0]
                            sp=spp
                            se=RAVDESS_EMOTIONS[np.argmax(spp)]
                            ss=float(spp[SPEECH_STRESS_IDX].sum())
                            sd=float(spp[SPEECH_DEPRESSION_IDX].sum())
                            os.unlink(tp)
                        except Exception as e:
                            st.error(f"Audio error: {e}")
                    show_results(fp,fe,fc,fs,fd,ann,sp,se,ss,sd)
        else:
            st.info("Upload files and click Detect")
