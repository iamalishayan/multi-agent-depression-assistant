#!/bin/bash
# Start Streamlit app for Mental Health Support Assistant

echo "Starting Mental Health Support Assistant..."
echo "Press Ctrl+C to stop the server"
echo ""

streamlit run ui.py --server.port 8501
