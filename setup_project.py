import os


def create_project_structure():
    """创建 Agentic Data Cleaner 的完整项目结构"""

    # 定义项目结构
    structure = {
        'agentic-data-cleaner': {
            'files': [
                'README.md',
                'pyproject.toml',
                'requirements.txt',
                '.env.example',
                '.gitignore'
            ],
            'dirs': {
                'demo_data': {
                    'files': [
                        'crm_export_dirty.csv',
                        'survey_dirty.xlsx',
                        'transactions_dirty.csv'
                    ]
                },
                'agent': {
                    'files': [
                        '__init__.py',
                        'agent.py',
                        'planner.py',
                        'skill_registry.py',
                        'intent.py',
                        'state.py'
                    ]
                },
                'skills': {
                    'files': [
                        '__init__.py',
                        'profiling.yaml',
                        'schema_normalization.yaml',
                        'missing_values.yaml',
                        'deduplication.yaml',
                        'outlier_handling.yaml',
                        'validation.yaml',
                        'diff_and_rollback.yaml',
                        'pattern_extraction.yaml',
                        'quality_metrics.yaml'
                    ]
                },
                'mcp_server': {
                    'files': [
                        '__init__.py',
                        'server.py'
                    ],
                    'dirs': {
                        'tools': {
                            'files': [
                                'profiling.py',
                                'normalize_schema.py',
                                'handle_missing.py',
                                'deduplicate.py',
                                'handle_outliers.py',
                                'validate_data.py',
                                'generate_diff.py',
                                'rollback.py',
                                'extract_patterns.py',
                                'compute_metrics.py'
                            ]
                        }
                    }
                },
                'schemas': {
                    'dirs': {
                        'tool_inputs': {
                            'files': [
                                'profiling_input.json',
                                'normalize_schema_input.json',
                                'handle_missing_input.json',
                                'deduplicate_input.json',
                                'outlier_input.json',
                                'validation_input.json'
                            ]
                        },
                        'tool_outputs': {
                            'files': [
                                'profiling_output.json',
                                'normalize_schema_output.json',
                                'handle_missing_output.json',
                                'deduplicate_output.json',
                                'diff_output.json',
                                'pattern_output.json',
                                'metrics_output.json'
                            ]
                        }
                    }
                },
                'artifacts': {
                    'dirs': {
                        'runs': {
                            'dirs': {
                                'run_2026_01_01_001': {
                                    'files': [
                                        'step_01_profile.json',
                                        'step_02_normalize.json',
                                        'step_03_missing.json',
                                        'final_report.json'
                                    ],
                                    'dirs': {
                                        'diffs': {
                                            'files': [
                                                'step_02_diff.json',
                                                'step_03_diff.json'
                                            ]
                                        },
                                        'data_versions': {
                                            'files': [
                                                'v0_raw.csv',
                                                'v1_normalized.csv',
                                                'v2_missing_handled.csv'
                                            ]
                                        }
                                    }
                                }
                            }
                        }
                    }
                },
                'cli': {
                    'files': [
                        '__init__.py',
                        'main.py'
                    ]
                },
                'tests': {
                    'files': [
                        'test_tools.py',
                        'test_agent_planner.py',
                        'test_diff_and_rollback.py'
                    ]
                }
            }
        }
    }

    # 文件内容模板
    file_templates = {
        'README.md': '''# Agentic Data Cleaner

An intelligent data cleaning system powered by LLM agents and MCP tools.

## Features
- Automated data profiling
- Schema normalization
- Missing value handling
- Deduplication
- Outlier detection
- Data validation
- Version control with rollback

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
python cli/main.py run --input data.csv --intent analytics
```
''',
        'requirements.txt': '''pandas>=2.0.0
numpy>=1.24.0
pydantic>=2.0.0
pyyaml>=6.0
python-dotenv>=1.0.0
''',
        '.env.example': '''# API Keys
ANTHROPIC_API_KEY=your_api_key_here

# Configuration
LOG_LEVEL=INFO
MAX_STEPS=10
''',
        '.gitignore': '''# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
.venv/

# IDE
.vscode/
.idea/
*.swp
*.swo

# Environment
.env

# Data
demo_data/*.csv
demo_data/*.xlsx
artifacts/runs/*/

# Distribution
dist/
build/
*.egg-info/
''',
        '__init__.py': '''"""Package initialization"""
''',
        'agent.py': '''"""Agent orchestrator - coordinates cleaning workflow"""

class DataCleaningAgent:
    """Main agent that orchestrates the data cleaning process"""
    
    def __init__(self):
        pass
    
    def run(self, input_data, intent):
        """Execute cleaning workflow based on intent"""
        # TODO: Implement agent logic
        pass
''',
        'planner.py': '''"""Generate cleaning plan based on data profile and intent"""

def generate_plan(profile_result, intent):
    """
    Generate a cleaning plan
    
    Args:
        profile_result: Data profiling results
        intent: User intent (analytics/reporting/modeling)
    
    Returns:
        List of cleaning steps with reasons
    """
    # TODO: Implement planner logic
    pass
''',
        'server.py': '''"""MCP server entry point"""

def start_server():
    """Start the MCP server"""
    # TODO: Implement MCP server
    pass

if __name__ == "__main__":
    start_server()
''',
        'main.py': '''"""CLI entry point for data cleaner"""

import argparse

def main():
    parser = argparse.ArgumentParser(description="Agentic Data Cleaner")
    parser.add_argument("--input", required=True, help="Input data file")
    parser.add_argument("--intent", required=True, 
                       choices=["analytics", "reporting", "modeling"],
                       help="Intended use of cleaned data")
    
    args = parser.parse_args()
    
    # TODO: Implement CLI logic
    print(f"Cleaning {args.input} for {args.intent}...")

if __name__ == "__main__":
    main()
'''
    }

    def create_structure(base_path, struct):
        """递归创建文件夹和文件"""
        for name, content in struct.items():
            current_path = os.path.join(base_path, name)

            # 创建目录
            if not os.path.exists(current_path):
                os.makedirs(current_path)
                print(f"✓ 创建文件夹: {current_path}")

            # 创建文件
            if 'files' in content:
                for file in content['files']:
                    file_path = os.path.join(current_path, file)
                    if not os.path.exists(file_path):
                        # 使用模板内容或默认内容
                        template_content = file_templates.get(file, '')

                        if not template_content:
                            # 根据文件类型生成默认内容
                            if file.endswith('.py'):
                                template_content = f'"""{file}\n\nTODO: Add implementation\n"""\n'
                            elif file.endswith('.yaml'):
                                template_content = f'# {file}\n# TODO: Define skill configuration\n'
                            elif file.endswith('.json'):
                                template_content = '{\n  "TODO": "Define schema"\n}\n'
                            elif file.endswith('.csv'):
                                template_content = '# Sample dirty data\n'
                            elif file.endswith('.xlsx'):
                                template_content = ''  # Binary file, leave empty
                            else:
                                template_content = f'# {file}\n'

                        with open(file_path, 'w', encoding='utf-8') as f:
                            f.write(template_content)
                        print(f"✓ 创建文件: {file_path}")

            # 递归创建子目录
            if 'dirs' in content:
                create_structure(current_path, content['dirs'])

    # 获取当前工作目录
    base_dir = os.getcwd()
    print(f"将在以下位置创建项目: {base_dir}\n")
    print("=" * 60)

    # 创建项目结构
    create_structure(base_dir, structure)

    print("=" * 60)
    print("\n✅ 项目结构创建完成！")
    print(f"\n📁 项目位置: {os.path.join(base_dir, 'agentic-data-cleaner')}")
    print("\n📋 下一步:")
    print("  1. cd agentic-data-cleaner")
    print("  2. pip install -r requirements.txt")
    print("  3. cp .env.example .env  # 配置环境变量")
    print("  4. python cli/main.py --help")
    print("\n🌲 查看项目结构:")
    print("  Windows: tree /F agentic-data-cleaner")
    print("  Mac/Linux: tree agentic-data-cleaner")


if __name__ == '__main__':
    create_project_structure()
