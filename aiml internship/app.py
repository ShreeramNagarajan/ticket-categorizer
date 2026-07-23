import streamlit as st
import joblib

st.set_page_config(
    page_title="Auto Email Categorizer",
    page_icon="📧",
    layout="wide"
)

model = joblib.load("model.pkl")


def get_priority(text):
    keywords = [
        "urgent",
        "critical",
        "down",
        "failed",
        "error",
        "not working",
        "immediately"
    ]

    text = text.lower()

    for word in keywords:
        if word in text:
            return "🔴 Urgent"

    return "🟢 Normal"


st.markdown("""
<style>

.stApp{
    background:#f5f7fb;
}

.main-title{
    background:linear-gradient(90deg,#2563eb,#7c3aed);
    color:white;
    padding:25px;
    border-radius:15px;
    text-align:center;
    font-size:38px;
    font-weight:bold;
}

.subtitle{
    text-align:center;
    color:gray;
    margin-bottom:25px;
}

.result-card{
    background:white;
    padding:25px;
    border-radius:15px;
    box-shadow:0px 4px 12px rgba(0,0,0,0.15);
}

.metric{
    font-size:20px;
    font-weight:bold;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:40px;
}

textarea{
    border-radius:10px !important;
}

</style>
""", unsafe_allow_html=True)


st.markdown("<div class='main-title'>📧 Auto Email / Ticket Categorizer</div>", unsafe_allow_html=True)

st.markdown(
"<div class='subtitle'>AI-powered Helpdesk Ticket Routing System</div>",
unsafe_allow_html=True
)

left,right=st.columns([2,1])

with left:

    subject=st.text_input(
        "📌 Ticket Subject",
        placeholder="Example: Refund not received"
    )

    body=st.text_area(
        "📝 Ticket Description",
        height=220,
        placeholder="Describe your issue here..."
    )

    predict=st.button(
        "🚀 Predict Category",
        use_container_width=True
    )


with right:

    st.info("""
### 💡 Sample Tickets

**Billing**
> Refund not received

**Technical**
> Website is down

**HR**
> Interview status

**General**
> Product enquiry
""")

if predict:

    text=subject+" "+body

    category=model.predict([text])[0]

    confidence=max(model.predict_proba([text])[0])*100

    priority=get_priority(text)

    if confidence<60:
        review="🟡 Needs Human Review"
    else:
        review="🟢 Auto Assigned"

    st.markdown("---")

    st.markdown("## 📊 Prediction Results")

    c1,c2,c3,c4=st.columns(4)

    with c1:
        st.metric(
            "Department",
            category
        )

    with c2:
        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

    with c3:
        st.metric(
            "Priority",
            priority
        )

    with c4:
        st.metric(
            "Status",
            review
        )

    st.markdown("### 🎯 Confidence Score")

    st.progress(confidence/100)

    if confidence>=90:
        st.success("Excellent confidence prediction.")

    elif confidence>=70:
        st.info("Good confidence prediction.")

    elif confidence>=60:
        st.warning("Medium confidence prediction.")

    else:
        st.error("Low confidence. Human review recommended.")

    st.markdown("### 📋 Ticket Summary")

    st.markdown(f"""
<div class="result-card">

**Subject**

{subject}

---

**Body**

{body}

---

### 🤖 AI Decision

- **Department:** {category}
- **Confidence:** {confidence:.2f}%
- **Priority:** {priority}
- **Routing:** {review}

</div>
""",unsafe_allow_html=True)

st.markdown("<div class='footer'>Built using Python • Scikit-learn • Streamlit</div>",unsafe_allow_html=True)