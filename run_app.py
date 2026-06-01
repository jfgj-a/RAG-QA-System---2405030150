import subprocess
import sys
import os

def main():
    # 获取当前目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 设置Streamlit配置环境变量
    os.environ['STREAMLIT_BROWSER_GATHER_USAGE_STATS'] = 'false'
    
    # 构建Streamlit运行命令
    streamlit_path = os.path.join(current_dir, 'venv', 'Scripts', 'streamlit.exe')
    app_path = os.path.join(current_dir, 'app.py')
    
    # 运行Streamlit应用
    subprocess.run([streamlit_path, 'run', app_path], check=True)

if __name__ == '__main__':
    main()