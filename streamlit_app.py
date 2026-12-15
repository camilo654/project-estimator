import streamlit as st

# Ajusta el nombre de la función según como la definiste en app/services/llm_service.py
from app.services.llm_service import generate_estimation

st.set_page_config(page_title="Project Estimator", page_icon="📊")
st.title("Estimador de Proyectos de Software")
st.caption("Pega la transcripción de una reunión para generar una estimación.")

# 1. Inicializar historial en session_state
if "messages" not in st.session_state:
    st.session_state.messages = []

# 2. Renderizar mensajes previos
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 3. Capturar nueva entrada del usuario
if prompt := st.chat_input("Pega aquí la transcripción de la reunión..."):
    # Guardar y mostrar mensaje del usuario
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Llamar al LLM y mostrar respuesta del asistente
    with st.chat_message("assistant"):
        with st.spinner("Generando estimación..."):
            result = generate_estimation(prompt)
            estimation = result["estimation"]
        st.markdown(estimation)

    # Guardar respuesta en el historial
    st.session_state.messages.append({"role": "assistant", "content": estimation})