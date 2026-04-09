
import os
import traceback
from dotenv import load_dotenv
from openai import OpenAI

# Load .env from root
dotenv_path = os.path.join(os.path.dirname(__file__), '../.env')
load_dotenv(dotenv_path)

api_key = os.environ.get('LLM_API_KEY')
base_url = os.environ.get('LLM_BASE_URL', 'https://api.openai.com/v1')
model = os.environ.get('LLM_MODEL_NAME', 'llama-3.1-8b-instant')

client = OpenAI(api_key=api_key, base_url=base_url)

def test_actual_ontology_generation():
    print(f"Testing actual ontology generation with model: {model}")
    
    system_prompt = """你是一个专业的知识图谱本体设计专家。你的任务 là phân tích văn bản và thiết kế Entity/Edge cho mô phỏng mạng xã hội.
    **重要：你必须输出有效的JSON格式数据，不要输出任何其他内容。**
    
    Yêu cầu: Xuất ra JSON có cấu trúc:
    {
        "entity_types": [{"name": "PascalCase", "description": "...", "attributes": [], "examples": []}],
        "edge_types": [{"name": "UPPER_CASE", "description": "...", "source_targets": []}],
        "analysis_summary": "..."
    }
    """
    
    user_message = "## 模拟需求\nTest simulation\n\n## 文档内容\nĐây là một tài liệu kiểm tra về Công ty X và bảo mật dữ liệu."
    
    try:
        print("Calling LLM...")
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.3,
            max_tokens=2000,
            response_format={"type": "json_object"}
        )
        print("Success!")
        print(f"Content: {response.choices[0].message.content}")
    except Exception as e:
        print(f"FAILED: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    test_actual_ontology_generation()
