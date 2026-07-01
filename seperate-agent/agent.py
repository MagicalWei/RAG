import os
import json
import csv
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import concurrent.futures

# 加载环境变量
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

MIMO_API_KEY = os.getenv("AIHUBMIX_API_KEY")
MIMO_BASE_URL = os.getenv("AIHUBMIX_BASE_URL", "https://api.aihubmix.com/v1")
MIMO_MODEL = os.getenv("AIHUBMIX_MODEL", "gpt-3.5-turbo")

if not MIMO_API_KEY:
    raise ValueError("未找到 AIHUBMIX_API_KEY，请检查 .env 文件。")

client = OpenAI(
    api_key=MIMO_API_KEY,
    base_url=MIMO_BASE_URL
)

# 定义需要遍历的文件夹
DISHES_DIR = Path(__file__).parent.parent / "dishes"

# 准备系统提示词
SYSTEM_PROMPT = """你是一个专门解析菜谱并将非结构化文本转换为结构化 JSON 数据的助手。
请仔细阅读输入的 Markdown 菜谱，提取以下字段并严格返回 JSON 格式（不要有多余的 Markdown 标记如 ```json）：
{
  "recipe_name": "菜品名称",
  "difficulty": "预估烹饪难度，如 '★★★'",
  "calories": "预估卡路里，数字+单位即可",
  "ingredients": [
    {
      "name": "食材名称（如 猪肉、鸡蛋、葱姜水、盐）",
      "amount": "用量（如 500克、2个、适量）",
      "role": "主料/辅料/调料等分类（可自行根据上下文判断）"
    }
  ]
}
如果原文缺少某些字段，请返回空字符串。确保提取的信息准确无误。
"""

def extract_recipe_info(md_content: str) -> dict:
    """调用大模型提取菜谱信息"""
    try:
        response = client.chat.completions.create(
            model=MIMO_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"请提取以下菜谱信息：\n\n{md_content}"}
            ],
            temperature=0.1,
            # 如果模型支持 response_format={"type": "json_object"} 可以加上，这里为兼容性先不加
        )
        
        raw_json = response.choices[0].message.content.strip()
        # 简单清理可能包含的 markdown 代码块标记
        if raw_json.startswith("```json"):
            raw_json = raw_json[7:]
        if raw_json.startswith("```"):
            raw_json = raw_json[3:]
        if raw_json.endswith("```"):
            raw_json = raw_json[:-3]
            
        return json.loads(raw_json.strip())
    except Exception as e:
        print(f"LLM 提取或解析失败: {e}")
        return None

def process_file(filepath: Path) -> dict:
    """处理单个文件并返回解析出的字典"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    print(f"正在处理: {filepath.name}")
    data = extract_recipe_info(content)
    if data:
        data['_source_file'] = filepath.name
    return data

def main():
    # 收集所有的 .md 文件
    md_files = list(DISHES_DIR.rglob("*.md"))
    print(f"共找到 {len(md_files)} 个 Markdown 菜谱文件。")
    
    nodes_csv_path = Path(__file__).parent / "nodes.csv"
    rel_csv_path = Path(__file__).parent / "relationships.csv"
    
    # 记录已经存在的 Ingredient 节点，防止重复写入
    existing_ingredients = set()
    
    # 如果文件不存在，则初始化表头；如果存在，则读取已经提取过的实体
    if not nodes_csv_path.exists():
        with open(nodes_csv_path, 'w', encoding='utf-8', newline='') as f:
            csv.writer(f).writerow(['id', 'label', 'name', 'difficulty', 'calories'])
    else:
        with open(nodes_csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get('label') == 'Ingredient':
                    existing_ingredients.add(row.get('id'))
                    
    if not rel_csv_path.exists():
        with open(rel_csv_path, 'w', encoding='utf-8', newline='') as f:
            csv.writer(f).writerow(['source_id', 'target_id', 'type', 'amount', 'role'])
    
    import time
    # 为了适配免费 API 的并发限制，使用单线程循环处理，边提取边写入
    for filepath in md_files:
        data = process_file(filepath)
        if data:
            # 追加写入 CSV
            with open(nodes_csv_path, 'a', encoding='utf-8', newline='') as f_node, \
                 open(rel_csv_path, 'a', encoding='utf-8', newline='') as f_rel:
                 
                 node_writer = csv.writer(f_node)
                 rel_writer = csv.writer(f_rel)
                 
                 recipe_name = data.get("recipe_name", "").strip()
                 if not recipe_name:
                     recipe_name = data.get("_source_file", "Unknown").replace(".md", "")
                     
                 recipe_id = f"Recipe_{recipe_name}"
                 
                 # 写入菜谱节点
                 node_writer.writerow([
                     recipe_id, 
                     "Recipe", 
                     recipe_name, 
                     data.get("difficulty", ""), 
                     data.get("calories", "")
                 ])
                 
                 # 写入食材节点和关系
                 for ing in data.get("ingredients", []):
                     ing_name = ing.get("name", "").strip()
                     if not ing_name:
                         continue
                     
                     ing_id = f"Ingredient_{ing_name}"
                     
                     if ing_id not in existing_ingredients:
                         node_writer.writerow([ing_id, "Ingredient", ing_name, "", ""])
                         existing_ingredients.add(ing_id)
                         
                     rel_writer.writerow([
                         recipe_id,
                         ing_id,
                         "CONTAINS",
                         ing.get("amount", ""),
                         ing.get("role", "")
                     ])
        
        # 每次请求后暂停 3 秒，防止触发 429 并发限制（可根据需要调整）
        time.sleep(3)

    print("全部提取完成！")
    print(f"节点数据保存至: {nodes_csv_path}")
    print(f"关系数据保存至: {rel_csv_path}")

if __name__ == "__main__":
    main()
