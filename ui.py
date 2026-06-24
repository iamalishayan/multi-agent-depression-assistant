# ui.py
import streamlit as st
import traceback

# Try to import the main system with error handling
try:
    from main_system import MentalHealthSystem
    SYSTEM_AVAILABLE = True
    import_error = None
except ImportError as e:
    SYSTEM_AVAILABLE = False
    import_error = str(e)

# Initialize system (with hash to bust cache when agents.py changes)
@st.cache_resource(show_spinner=False)
def load_system():
    if SYSTEM_AVAILABLE:
        try:
            system = MentalHealthSystem()
            return system
        except Exception as e:
            st.error(f"Error initializing system: {e}")
            st.code(traceback.format_exc())
            return None
    return None

def main():
    st.title("Mental Health Support Assistant")
    
    # Add cache clear button in sidebar for debugging
    with st.sidebar:
        st.write("### Debug Options")
        if st.button("🔄 Reload System"):
            st.cache_resource.clear()
            st.rerun()
        
        st.write("---")
        st.write("**System Info:**")
        if SYSTEM_AVAILABLE:
            st.success("✓ System loaded")
        else:
            st.error("✗ System unavailable")
    
    if not SYSTEM_AVAILABLE:
        st.error("❌ System Dependencies Missing")
        st.write("The mental health system cannot be loaded due to missing dependencies:")
        st.code(import_error)
        st.write("**Common solutions:**")
        st.write("1. Install missing packages: `pip install langchain langchain-community langchain-core`")
        st.write("2. Make sure Ollama is installed and running")
        st.write("3. Check if all required packages from requirements.txt are installed")
        
        # Show a simple form for testing
        st.subheader("Test Interface (Limited Functionality)")
        user_input = st.text_input("Enter a message to test the interface:")
        if user_input:
            st.info(f"You entered: {user_input}")
            st.warning("⚠️ Full AI functionality is not available due to missing dependencies.")
        return
    
    st.write("This is a private, AI-powered assistant for mental health support.")
    
    # Initialize system
    system = load_system()
    if not system:
        st.error("Failed to initialize the mental health system. Please check the logs.")
        return
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # User input
    if prompt := st.chat_input("How are you feeling today?"):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = system.process_user_input(prompt)
                    response = result["response"]
                    
                    # Show emotion analysis in expander for debugging
                    with st.expander("🔍 Emotion Analysis", expanded=False):
                        st.json(result["emotion_analysis"])
                    
                    st.markdown(response)
                    
                    # Display recommendations
                    if result["recommendations"].get("recommendations"):
                        st.subheader("Recommended Resources:")
                        for rec in result["recommendations"]["recommendations"]:
                            st.markdown(f"**{rec['title']}** ({rec['type']})")
                            st.markdown(rec['description'])
                            st.caption(f"Source: {rec.get('source', 'N/A')}")
                            st.write("")  # spacing
                except Exception as e:
                    st.error(f"Error processing your input: {e}")
                    st.code(traceback.format_exc())
                    response = "I apologize, but I'm experiencing technical difficulties. Please try again later."
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    main()