import streamlit as st
import pandas as pd
from google import genai
from google.genai import types
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import base64
from io import BytesIO

st.set_page_config(
    page_title="Ask Your CSV",
    page_icon="📊",
    layout="wide" 
    
)
client=genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

# Helper function for export
def export_conversation():
    """Export conversation history as HTML (works like PDF when printed)"""
    if not st.session_state.messages:
        return None
    
    # Create HTML content with embedded styles
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            h1 {{ color: #333; }}
            h2 {{ color: #666; margin-top: 30px; }}
            h3 {{ color: #888; margin-top: 20px; }}
            .question {{ background-color: #f0f0f0; padding: 10px; border-radius: 5px; margin: 10px 0; }}
            .answer {{ padding: 10px; margin: 10px 0; }}
            .metadata {{ color: #999; font-size: 14px; }}
            code {{ background-color: #f5f5f5; padding: 2px 4px; border-radius: 3px; }}
            pre {{ background-color: #f5f5f5; padding: 10px; border-radius: 5px; overflow-x: auto; }}
        </style>
    </head>
    <body>
        <h1>Data Analysis Report</h1>
        <p class="metadata">Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
    """
    
    # Add data summary
    if st.session_state.df is not None:
        html_content += f"""
        <h2>Dataset Information</h2>
        <ul>
            <li>Total Rows: {st.session_state.df.shape[0]}</li>
            <li>Total Columns: {st.session_state.df.shape[1]}</li>
            <li>Column Names: {', '.join(st.session_state.df.columns)}</li>
        </ul>
        """
    
    # Add conversation
    html_content += "<h2>Analysis Conversation</h2>"
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            html_content += f'<div class="question"><strong>Question:</strong> {msg["content"]}</div>'
        else:
            # Convert markdown code blocks to HTML
            content = msg["content"].replace("```python", "<pre><code>").replace("```", "</code></pre>")
            html_content += f'<div class="answer"><strong>Analysis:</strong><br>{content}</div>'
            if "figure" in msg:
                html_content += '<p><em>[Visualization generated - see application for details]</em></p>'
    
    html_content += """
    </body>
    </html>
    """
    
    return html_content


if "messages" not in st.session_state:
    st.session_state.messages=[]
if "df" not in st.session_state:
    st.session_state.df=None
if "data_summary" not in st.session_state:
    st.session_state.data_summary=None

st.title("📊 Ask Your CSV")
st.markdown("Upload your data and chill, we''l do the analytics baby")
            
with st.sidebar:
    st.header("Upload your CSV")
    uploaded_file=st.file_uploader("upload csv", type=["csv"])

    if uploaded_file:
        df=pd.read_csv(uploaded_file)

        st.session_state.data_summary = {
                "shape": df.shape,
                "columns": df.columns.tolist(),
                "dtypes": df.dtypes.to_dict(),
                "sample": df.head(3).to_dict(),
                "stats": df.describe().to_dict() if not df.empty else {}
            }

        st.success(f"Loaded {df.shape[0]} X {df.shape[1]}")
        st.session_state.df=df

        try:
            with st.expander("Data Proveiw"):
                st.dataframe(df.head())

            with st.expander("Data Summary"):
                col1,col2=st.columns(2)
                with col1:
                    st.metric("Total rows", df.shape[0])
                    st.metric("Total columns", df.shape[1])
                with col2:
                    st.metric("Memory Usage",f"{df.memory_usage().sum()/1024:.2f} KB")
                    st.metric("Missing Values", f"{df.isnull().sum().sum()}")

        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
            st.info("Please make sure your file is a valid CSV format.")

    else:
       st.info("Upload a CSV file to start analyzing!")

if st.session_state.df is not None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "figure" in msg:
                st.pyplot(msg["figure"])
        df=st.session_state.df
    user_input=st.chat_input("Ask a question about your data", key="user_input")
    if user_input:
        st.session_state.messages.append({'role':'user','content':user_input})
        with st.chat_message("user"):
            st.markdown(user_input) 
    
        if len(df)>100:
            data_context=f""" 
            dataset shape : {st.session_state.data_summary['shape']}
            columns : {st.session_state.data_summary['columns']}
            data types : { st.session_state.data_summary['dtypes']}
            sample rows : {st.session_state.data_summary['sample']}
            Basic stats:{st.session_state.data_summary['stats']}
            """
        else:
            data_context=f"""
            Full datset:{df.to_string()}"""

        system_prompt=f"""You are a helpful data analyst assistant. 
        
        The user has uploaded a CSV file with the following information:
        {data_context}
        
        The data is loaded in a pandas DataFrame called `df`.
        
        Guidelines:
        - Answer the user's question clearly and concisely
        - If the question requires analysis, write Python code using pandas, matplotlib, or seaborn
        - For visualizations, always use plt.figure() before plotting and include plt.tight_layout()
        - Always validate data before operations (check for nulls, data types, etc.)
        - If you can't answer due to data limitations, explain why
        - Keep responses focused on the data and question asked
        - Summarize your findings, insights, and any relevant statistics or visual trends.
        - Focus on delivering the results and what they mean, not on how to get them.
        - If a chart or visualization would help, display the chart in the response using matplotlib or seaborn.
        - If a user asks for a specific visualization, display the chart in the response using matplotlib or seaborn.
        
        When writing code:
        - Import statements are already done (pandas as pd, matplotlib.pyplot as plt, seaborn as sns)
        - The dataframe is available as 'df'
        - For plots, use plt.figure(figsize=(10, 6)) for better display
        - Always add titles and labels to plots
        """
        with st.chat_message("assistant"):
            st.spinner("Anal data...")
            try:
                history = []
                for msg in st.session_state.messages[-6:]:
                    content=msg['content']
                    if len(content)>500:
                        content=content[:500]+"..."

                    role = "model" if msg["role"] == "assistant" else "user"
                    history.append(
                        types.Content(
                            role=role,
                            parts=[types.Part.from_text(text=msg["content"])]
                        )
                    )

                    contents = history + [
                        types.Content(
                            role="user",
                            parts=[types.Part.from_text(text=user_input)]
                        )
                    ]
                
                response = client.models.generate_content(
                    model="gemini-3.5-flash",
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt
                    ),
                )
                reply=response.text
                st.markdown(reply)
            
                if "```python" in reply:
                    exec_globals = {
                        "df": df,
                        "pd": pd,
                        "plt": plt,
                        "sns": sns,
                        "st": st,
                    }

                    code_blocks = reply.split("```python")[1:]
                    for block in code_blocks:
                        code = block.split("```")[0].strip()
                        try:
                            exec(code, exec_globals)
                            fig = plt.gcf()
                            if fig.get_axes():
                                st.pyplot(fig)
                                st.session_state.messages.append(
                                    {
                                        'role':'assistant',
                                        'content':reply,
                                        'figure':fig
                                    }
                                )
                            else:
                                st.session_state.messages.append({
                                    'role':'assistant',
                                    'content':reply
                                })
                            plt.close(fig)

                        except Exception as e:
                            st.error(f"Error executing code: {str(e)}")
                            


                st.session_state.messages.append({"role": "assistant", "content": reply})
            except Exception as e:
                st.error(f"Error generating response: {str(e)}")    
                st.info("Please try again later.")


else:
    col1,col2,col3=st.columns([1,2,1])
    with col2:
        st.info("Upload a CSV file to start analyzing!")
        st.markdown("**Example Questions:**")
        st.markdown("""
                    What are the main trends in my data?
                    - Show me a correlation matrix
                    - Create a bar chart of the top 10 categories
                    - What's the average value by month?
                    - Are there any outli in the price column?
                    - What is the average sales by region?""")
    
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 12px;'>
💡 Tip: Be specific with your questions for better results | 
🔒 Your data stays private and is not stored
</div>
""", unsafe_allow_html=True)