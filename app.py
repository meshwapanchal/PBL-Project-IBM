import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="AI Career Compass", page_icon="🧭", layout="wide")

SKILL_LABELS = {
    "python":"Python", "java":"Java", "c_cpp":"C/C++", "html_css":"HTML/CSS",
    "javascript":"JavaScript", "sql":"SQL", "data_analysis":"Data Analysis",
    "machine_learning":"Machine Learning", "deep_learning":"Deep Learning",
    "communication":"Communication", "problem_solving":"Problem Solving",
    "design":"UI/UX Design", "networking":"Networking",
    "cybersecurity":"Cybersecurity", "cloud":"Cloud Computing"
}

@st.cache_resource
def load_model():
    data = pd.read_csv("career_dataset.csv")
    features = list(SKILL_LABELS.keys())
    X, y = data[features], data["career"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=180, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    score = accuracy_score(y_test, model.predict(X_test))
    return model, features, score, len(data)

model, features, test_score, data_size = load_model()

st.markdown("""
<style>
.main {background: #f6f8fc;}
.block-container {padding-top: 2rem; max-width: 1100px;}
.hero {padding: 26px 30px; border-radius: 18px; color: white;
background: linear-gradient(115deg,#183b72,#5865c9);}
.hero h1 {font-size: 36px; margin-bottom: 4px;}
.hero p {font-size: 16px; opacity: .94;}
.small-note {color:#64748b;font-size:13px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🧭 AI Career Compass</h1><p>Discover career paths that match your skills and interests.</p></div>', unsafe_allow_html=True)
st.write("")
left, right = st.columns([1.25, 0.75], gap="large")

with left:
    st.subheader("Build your skill profile")
    st.write("Select the skills you already have. Choose at least one.")
    chosen_labels = st.multiselect(
        "Your skills",
        options=[SKILL_LABELS[s] for s in features],
        default=["Python", "Problem Solving", "Communication"]
    )
    selected = [key for key, label in SKILL_LABELS.items() if label in chosen_labels]
    if st.button("✨ Find my career matches", type="primary", use_container_width=True):
        if not selected:
            st.warning("Please select at least one skill to continue.")
        else:
            input_row = pd.DataFrame([[1 if f in selected else 0 for f in features]], columns=features)
            probabilities = model.predict_proba(input_row)[0]
            ranked = sorted(zip(model.classes_, probabilities), key=lambda x: x[1], reverse=True)[:3]
            st.session_state["results"] = ranked
            st.session_state["selected"] = chosen_labels

with right:
    st.subheader("Project snapshot")
    c1,c2 = st.columns(2)
    c1.metric("Training examples", f"{data_size}")
    c2.metric("Career paths", f"{len(model.classes_)}")
    st.info("The model uses a Random Forest classifier trained on a sample skills dataset.")
    st.caption(f"Hold-out test accuracy on this dataset: {test_score:.0%}. This is a learning-project metric, not a guarantee of real-world career success.")

if "results" in st.session_state:
    st.divider()
    st.subheader("Your top career recommendations")
    st.caption("Scores show the model's relative confidence across the career classes.")
    cols = st.columns(3)
    for i, (career, probability) in enumerate(st.session_state["results"]):
        with cols[i]:
            st.markdown(f"### {i+1}. {career}")
            st.progress(float(probability))
            st.metric("Match score", f"{probability:.1%}")
            st.write({
                "Data Scientist":"Analyses data and builds insights using statistics and machine learning.",
                "Machine Learning Engineer":"Develops and deploys machine learning models.",
                "Web Developer":"Builds and maintains websites and web applications.",
                "Software Developer":"Designs, codes and tests software applications.",
                "Cybersecurity Analyst":"Helps protect systems, networks and information.",
                "Cloud Engineer":"Builds and manages cloud-based infrastructure.",
                "UI/UX Designer":"Creates useful and user-friendly digital experiences.",
                "Database Administrator":"Organises, secures and maintains databases.",
                "AI Research Assistant":"Supports experiments and research in artificial intelligence.",
                "Frontend Developer":"Builds the visual and interactive parts of websites."
            }.get(career, "Explore this career path and its required skills."))
    st.success("Tip: Treat these results as career exploration guidance. Research course requirements and try a small project before choosing a path.")

with st.expander("About this project"):
    st.write("AI Career Compass is an educational machine-learning prototype. It uses a Random Forest classifier to map a student's selected skills to career categories.")
    st.write("Dataset: a small synthetic dataset created for this internship demonstration. It is not collected from real students or employers.")
    st.write("Limitations: recommendations depend on the dataset and selected skills. The tool does not assess personality, grades, location, salary or job-market demand.")
st.markdown('<p class="small-note">Built with Python, Pandas, Scikit-learn and Streamlit · Internship project prototype</p>', unsafe_allow_html=True)
