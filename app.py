import streamlit as st
import torch
from torchvision import transforms
from torchvision.models import vit_b_16
from PIL import Image
import numpy as np
import os
import time
from datetime import datetime

# Import the chatbot function
try:
    from chatbot import create_diabetic_retinopathy_chatbot
    CHATBOT_AVAILABLE = True
except ImportError as e:
    st.error(f"❌ Diabetic Retinopathy Chatbot not found: {str(e)}")
    CHATBOT_AVAILABLE = False

# ---- Page Configuration ----
st.set_page_config(
    page_title="RetinalCare - AI Medical Assistant",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---- Custom CSS ----
def load_custom_css():
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #4CAF50, #45a049);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
    }

    .page-header {
        color: #2E7D32;
        border-bottom: 2px solid #4CAF50;
        padding-bottom: 0.5rem;
        margin-bottom: 1.5rem;
    }

    .info-card {
        background: #f8f9fa;
        border-left: 4px solid #4CAF50;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }

    .risk-card {
        padding: 20px;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid;
    }

    .message {
        margin: 0.5rem 0;
        padding: 0.75rem 1rem;
        border-radius: 12px;
        max-width: 85%;
        word-wrap: break-word;
    }

    .user-message {
        background: #007bff;
        color: white;
        margin-left: auto;
        text-align: right;
    }

    .bot-message {
        background: #e9ecef;
        color: #333;
        margin-right: auto;
    }

    .chat-container {
        height: 0x;
        overflow-y: auto;
        border: 1px solid #dee2e6;
        border-radius: 10px;
        padding: 1rem;
        background: #fafafa;
        margin-bottom: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

# ---- Initialize Chatbot ----
@st.cache_resource
def initialize_chatbot():
    if CHATBOT_AVAILABLE:
        try:
            print("🔄 Initializing chatbot...")
            chatbot_func = create_diabetic_retinopathy_chatbot()
            print("✅ Chatbot initialized successfully!")
            return chatbot_func
        except Exception as e:
            st.error(f"❌ Failed to initialize chatbot: {str(e)}")
            return None
    return None

# ---- Load Model ----
@st.cache_resource
def load_model():
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model_path = os.path.join(os.getcwd(), 'retina_large_vit_model_version1.pth')

        if not os.path.exists(model_path):
            st.error(f"❌ Model file not found: {model_path}")
            return None, None

        num_classes = 5
        model = vit_b_16(weights=None)
        model.heads.head = torch.nn.Linear(model.heads.head.in_features, num_classes)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        model.to(device)

        return model, device
    except Exception as e:
        st.error(f"❌ Failed to load model: {str(e)}")
        return None, None

# ---- Preprocessing ----
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ---- Risk Information ----
def get_risk_info(dr_grade):
    risk_mapping = {
        0: {"dr_label": "No Diabetic Retinopathy", "heart_risk": "Low Risk", "color": "#28a745",
            "message": "✅ **You appear to be healthy!** Your retinal analysis shows no signs of diabetic retinopathy.",
            "advice": "Continue maintaining a healthy lifestyle with regular exercise and a balanced diet."},
        1: {"dr_label": "Mild Diabetic Retinopathy", "heart_risk": "Moderate Risk", "color": "#ffc107",
            "message": "⚠️ **Mild risk detected.** Your retinal analysis shows early signs that may indicate increased cardiovascular risk.",
            "advice": "Consider consulting with your healthcare provider for a comprehensive cardiovascular assessment."},
        2: {"dr_label": "Moderate Diabetic Retinopathy", "heart_risk": "High Risk", "color": "#fd7e14",
            "message": "🔶 **Moderate risk detected.** Your retinal analysis indicates significant changes that correlate with elevated heart disease risk.",
            "advice": "We recommend scheduling an appointment with a cardiologist for further evaluation and monitoring."},
        3: {"dr_label": "Severe Diabetic Retinopathy", "heart_risk": "Very High Risk", "color": "#dc3545",
            "message": "🚨 **High risk detected.** Your retinal analysis shows severe changes strongly associated with cardiovascular complications.",
            "advice": "Immediate consultation with both an ophthalmologist and cardiologist is strongly recommended."},
        4: {"dr_label": "Proliferative Diabetic Retinopathy", "heart_risk": "Extremely High Risk", "color": "#bd2130",
            "message": "🆘 **Very high risk detected.** Your retinal analysis indicates advanced changes with significantly elevated cardiovascular risk.",
            "advice": "Urgent medical attention required. Please consult with specialists immediately for comprehensive care."}
    }
    return risk_mapping.get(dr_grade, risk_mapping[0])

# ---- Prediction Function ----
def predict_heart_risk(image, model, device):
    try:
        input_tensor = preprocess(image).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            predicted_class = int(torch.argmax(outputs, dim=1).item())
        return predicted_class, probabilities
    except Exception as e:
        st.error(f"❌ Prediction error: {str(e)}")
        return None, None

# ---- Add Chat Message Function ----
def add_chat_message(role, content, chatbot=None):
    """Add a message to chat and get bot response if needed"""
    current_time = datetime.now().strftime("%H:%M")

    # Add user message
    st.session_state.chat_messages.append({
        "role": role,
        "content": content,
        "time": current_time
    })

    # Get bot response if this is a user message
    if role == "user" and chatbot and CHATBOT_AVAILABLE:
        try:
            bot_response = chatbot(content)
            st.session_state.chat_messages.append({
                "role": "assistant",
                "content": bot_response,
                "time": current_time
            })
        except Exception as e:
            error_msg = f"I'm sorry, I'm having trouble: {str(e)}"
            st.session_state.chat_messages.append({
                "role": "assistant",
                "content": error_msg,
                "time": current_time
            })
    elif role == "user" and not CHATBOT_AVAILABLE:
        st.session_state.chat_messages.append({
            "role": "assistant",
            "content": "I'm sorry, the AI assistant is currently not available.",
            "time": current_time
        })

# ============================================================================
# PAGE 1: RETINAL IMAGE ANALYSIS
# ============================================================================
def show_analysis_page():
    st.markdown("""
    <div class="main-header">
        <h1>🫀 RetinalCare - Heart Disease Risk Assessment</h1>
        <p>AI-powered cardiovascular risk prediction through retinal image analysis</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<h2 class="page-header">📤 Upload Retinal Image</h2>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Choose a retinal image...",
            type=['png', 'jpg', 'jpeg'],
            help="Upload a clear fundus photograph of the retina"
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Retinal Image", use_container_width=True)

            if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
                with st.spinner("🔬 Analyzing retinal image..."):
                    model_result = load_model()
                    if model_result[0] is not None:
                        model, device = model_result
                        prediction_result = predict_heart_risk(image, model, device)

                        if prediction_result[0] is not None:
                            predicted_class, probabilities = prediction_result
                            st.session_state.prediction_results = {
                                'predicted_class': predicted_class,
                                'probabilities': probabilities
                            }
                            st.success("✅ Analysis complete!")
                            st.rerun()

        st.markdown("""
        <div class="info-card">
            <h4>📋 How It Works</h4>
            <ol>
                <li>Upload a retinal fundus image</li>
                <li>AI analyzes retinal blood vessels</li>
                <li>Predicts diabetic retinopathy grade</li>
                <li>Estimates heart disease risk</li>
            </ol>
            <p><strong>⚠️ Disclaimer:</strong> This is a screening tool and should not replace professional medical diagnosis.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown('<h2 class="page-header">📊 Analysis Results</h2>', unsafe_allow_html=True)

        if hasattr(st.session_state, 'prediction_results'):
            results = st.session_state.prediction_results
            predicted_class = results['predicted_class']
            probabilities = results['probabilities']

            risk_info = get_risk_info(predicted_class)

            st.markdown(f"""
            <div class="risk-card" style="background-color: {risk_info['color']}20; border-color: {risk_info['color']}">
                <h2 style="color: {risk_info['color']}; margin: 0;">{risk_info['heart_risk']}</h2>
                <p style="margin: 5px 0;"><strong>Detected:</strong> {risk_info['dr_label']}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")
            st.markdown(risk_info['message'])
            st.markdown(f"**💡 Recommendation:** {risk_info['advice']}")

            with st.expander("📈 View Detailed Analysis"):
                st.subheader("Prediction Confidence")
                dr_labels = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']
                for i, (label, prob) in enumerate(zip(dr_labels, probabilities)):
                    percentage = prob * 100
                    st.markdown(f"**{label}:** {percentage:.1f}%")
                    st.progress(prob.item())

            if st.button("💬 Chat with AI Assistant", type="secondary", use_container_width=True):
                st.session_state.page = "Chatbot"
                st.rerun()
        else:
            st.info("👆 Upload a retinal image and click 'Analyze' to see your heart disease risk assessment.")

# ============================================================================
# PAGE 2: CHATBOT
# ============================================================================
def show_chatbot_page():
    st.markdown("""
    <div class="main-header">
        <h1>🤖 Diabetic Retinopathy AI Assistant</h1>
        <p>Expert medical knowledge about diabetic retinopathy and eye health</p>
    </div>
    """, unsafe_allow_html=True)

    chatbot = initialize_chatbot()

    # Initialize chat messages
    if 'chat_messages' not in st.session_state:
        st.session_state.chat_messages = [{
            "role": "assistant",
            "content": """👋 **Welcome to your Diabetic Retinopathy AI Assistant!

I can help you understand diabetic retinopathy and answer questions about:
• **Symptoms and stages** of diabetic retinopathy
• **Treatment options** and medical procedures  
• **Prevention strategies** and lifestyle changes
• **Understanding test results** and medical terms
• **When to see a doctor** and what to expect

Feel free to ask me anything about diabetic retinopathy! 👁️🩺""",
            "time": datetime.now().strftime("%H:%M")
        }]

    # Display chat messages in a scrollable container
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)

    for message in st.session_state.chat_messages:
        if message["role"] == "user":
            st.markdown(f"""
            <div class="message user-message">
                {message["content"]}
                <div style="font-size: 0.8em; margin-top: 0.25rem; opacity: 0.7;">
                    {message.get("time", "")}
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            content = message["content"].replace("**", "<strong>").replace("**", "</strong>")
            content = content.replace("•", "→")
            st.markdown(f"""
            <div class="message bot-message">
                {content}
                <div style="font-size: 0.8em; margin-top: 0.25rem; opacity: 0.7;">
                    {message.get("time", "")}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Chat input using form - no session state conflicts
    st.markdown("---")

    with st.form("main_chat_form", clear_on_submit=True):
        col1, col2 = st.columns([4, 1])
        with col1:
            user_input = st.text_input("Ask about diabetic retinopathy...",
                                     placeholder="Type your question...",
                                     label_visibility="collapsed")
        with col2:
            send_button = st.form_submit_button("Send", type="primary", use_container_width=True)

        if send_button and user_input.strip():
            add_chat_message("user", user_input, chatbot)
            st.rerun()

    # Quick questions - completely separate buttons with no conflicts
    st.markdown("### 🚀 Quick Questions:")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("What is diabetic retinopathy?", use_container_width=True, key="btn_what_is"):
            add_chat_message("user", "What is diabetic retinopathy?", chatbot)
            st.rerun()

    with col2:
        if st.button("What are the symptoms?", use_container_width=True, key="btn_symptoms"):
            add_chat_message("user", "What are the symptoms of diabetic retinopathy?", chatbot)
            st.rerun()

    with col3:
        if st.button("How is it treated?", use_container_width=True, key="btn_treatment"):
            add_chat_message("user", "How is diabetic retinopathy treated?", chatbot)
            st.rerun()

    col4, col5, col6 = st.columns(3)

    with col4:
        if st.button("Prevention tips", use_container_width=True, key="btn_prevention"):
            add_chat_message("user", "How can I prevent diabetic retinopathy?", chatbot)
            st.rerun()

    with col5:
        if st.button("When to see doctor?", use_container_width=True, key="btn_doctor"):
            add_chat_message("user", "When should I see a doctor for diabetic retinopathy?", chatbot)
            st.rerun()

    with col6:
        if st.button("Clear chat", use_container_width=True, key="btn_clear"):
            # Keep only welcome message
            welcome_msg = st.session_state.chat_messages[0]
            st.session_state.chat_messages = [welcome_msg]
            st.rerun()


# ============================================================================
# MAIN APPLICATION
# ============================================================================
def main():
    load_custom_css()

    if 'page' not in st.session_state:
        st.session_state.page = "Analysis"

    # Sidebar navigation
    with st.sidebar:
        st.markdown("# 🏥 RetinalCare")
        st.markdown("**AI-Powered Eye Health Assessment**")
        st.markdown("---")

        # Page navigation
        current_page = st.radio(
            "Navigate to:",
            ["Analysis", "Chatbot"],
            index=0 if st.session_state.page == "Analysis" else 1,
            key="page_navigation"
        )

        if current_page != st.session_state.page:
            st.session_state.page = current_page
            st.rerun()

        st.markdown("---")

        # Quick navigation buttons
        if st.button("📊 Risk Analysis", use_container_width=True, 
                    type="primary" if st.session_state.page == "Analysis" else "secondary"):
            st.session_state.page = "Analysis"
            st.rerun()

        if st.button("💬 AI Assistant", use_container_width=True,
                    type="primary" if st.session_state.page == "Chatbot" else "secondary"):
            st.session_state.page = "Chatbot"
            st.rerun()

        st.markdown("---")
        st.markdown("""
        ### ℹ️ About RetinalCare
        **Features:**
        - 🔬 **AI Image Analysis** - Advanced retinal scan analysis
        - 🫀 **Risk Assessment** - Heart disease risk prediction
        - 🤖 **AI Assistant** - Expert diabetic retinopathy guidance
        - 📱 **Easy to Use** - Professional medical interface

        **⚠️ Medical Disclaimer:** This tool is for screening purposes only and should not replace professional medical diagnosis.
        """)

        # System status
        if CHATBOT_AVAILABLE:
            st.success("✅ AI Assistant Ready")
        else:
            st.error("❌ AI Assistant Unavailable")

    # Display selected page
    if st.session_state.page == "Analysis":
        show_analysis_page()
    elif st.session_state.page == "Chatbot":
        show_chatbot_page()

if __name__ == "__main__":
    main()
