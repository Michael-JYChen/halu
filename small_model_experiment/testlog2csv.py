import re
from typing import List, Dict, Optional


def extract_log_data(log_file_path: str, output_file_path: str = 'extracted_data.txt'):
    """
    从日志文件中提取关键信息

    参数:
        log_file_path: 输入日志文件路径
        output_file_path: 输出文件路径
    """

    results = []

    with open(log_file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 按照分隔符分割每个Step
    steps = content.split('=' * 80)

    for step in steps:
        if not step.strip():
            continue

        data = {}

        # 提取Step编号
        step_match = re.search(r'Step (\d+)/(\d+)', step)
        if step_match:
            data['step'] = f"{step_match.group(1)}/{step_match.group(2)}"

        # 提取Token
        token_match = re.search(r"Token:\s*'([^']+)'\s*\(ID:\s*(\d+)\)", step)
        if token_match:
            data['token'] = token_match.group(1)
            data['token_id'] = token_match.group(2)

        # 提取风险评分 (HAD, Probe, Final)
        risk_match = re.search(
            r'风险评分:\s*HAD=([\d.]+)\s*\|\s*(?:Entropy=([\d.]+)\s*\|\s*)?Probe=([\d.]+)\s*\|\s*Final=([\d.]+)',
            step
        )
        if risk_match:
            data['had_score'] = risk_match.group(1)
            data['probe_score'] = risk_match.group(3)
            data['final_score'] = risk_match.group(4)

        # 提取证据置信度
        confidence_match = re.search(r'证据置信度:\s*([\d.]+)', step)
        if confidence_match:
            data['evidence_confidence'] = confidence_match.group(1)

        # 提取风险状态
        status_match = re.search(r'风险状态:\s*([^\(]+)\s*\(连续高风险=(\d+)\)', step)
        if status_match:
            data['risk_status'] = status_match.group(1).strip()
            data['consecutive_high_risk'] = status_match.group(2)

        # 提取[Risk Score]
        risk_score_match = re.search(r'\[Risk Score\]\s*([\d.]+)', step)
        if risk_score_match:
            data['risk_score'] = risk_score_match.group(1)

        # 提取预测类型 (放到最后)
        prediction_match = re.search(r'预测类型:\s*([^\(]+)\s*\(ID=(\d+),\s*Prob=([\d.]+)\)', step)
        if prediction_match:
            data['prediction_type'] = prediction_match.group(1).strip()
            data['prediction_prob'] = prediction_match.group(3)

        # 只添加包含有效数据的记录
        if data and 'token' in data:
            results.append(data)

    # 写入输出文件
    with open(output_file_path, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("数据提取结果\n")
        f.write("=" * 100 + "\n\n")

        for i, data in enumerate(results, 1):
            f.write(f"记录 {i}\n")
            f.write("-" * 100 + "\n")

            # 基本信息
            if 'step' in data:
                f.write(f"Step: {data['step']}\n")
            f.write(f"Token: {data.get('token', 'N/A')} (ID: {data.get('token_id', 'N/A')})\n")

            # 风险评分
            f.write(f"风险评分:\n")
            f.write(f"  - HAD: {data.get('had_score', 'N/A')}\n")
            f.write(f"  - Probe: {data.get('probe_score', 'N/A')}\n")
            f.write(f"  - Final: {data.get('final_score', 'N/A')}\n")

            # 证据置信度
            f.write(f"证据置信度: {data.get('evidence_confidence', 'N/A')}\n")

            # 风险状态
            if 'risk_status' in data:
                f.write(f"风险状态: {data['risk_status']} (连续高风险={data.get('consecutive_high_risk', 'N/A')})\n")

            # Risk Score
            if 'risk_score' in data:
                f.write(f"[Risk Score]: {data['risk_score']}\n")

            # 预测类型 (放在最后)
            if 'prediction_type' in data:
                f.write(f"预测类型: {data['prediction_type']} (概率: {data.get('prediction_prob', 'N/A')})\n")

            f.write("\n")

    print(f"提取完成！共处理 {len(results)} 条记录")
    print(f"结果已保存到: {output_file_path}")

    return results


def extract_to_csv(log_file_path: str, output_csv_path: str = 'extracted_data.csv'):
    """
    将提取的数据保存为CSV格式
    """
    import csv

    results = []

    with open(log_file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    steps = content.split('=' * 80)

    for step in steps:
        if not step.strip():
            continue

        data = {}

        step_match = re.search(r'Step (\d+)/(\d+)', step)
        if step_match:
            data['Step'] = step_match.group(1)

        token_match = re.search(r"Token:\s*'([^']+)'\s*\(ID:\s*(\d+)\)", step)
        if token_match:
            data['Token'] = token_match.group(1)
            data['Token_ID'] = token_match.group(2)

        risk_match = re.search(
            r'风险评分:\s*HAD=([\d.]+)\s*\|\s*(?:Entropy=([\d.]+)\s*\|\s*)?Probe=([\d.]+)\s*\|\s*Final=([\d.]+)',
            step
        )
        if risk_match:
            data['HAD_Score'] = risk_match.group(1)
            data['Probe_Score'] = risk_match.group(3)
            data['Final_Score'] = risk_match.group(4)

        confidence_match = re.search(r'证据置信度:\s*([\d.]+)', step)
        if confidence_match:
            data['Evidence_Confidence'] = confidence_match.group(1)

        status_match = re.search(r'风险状态:\s*([^\(]+)\s*\(连续高风险=(\d+)\)', step)
        if status_match:
            data['Risk_Status'] = status_match.group(1).strip()
            data['Consecutive_High_Risk'] = status_match.group(2)

        risk_score_match = re.search(r'\[Risk Score\]\s*([\d.]+)', step)
        if risk_score_match:
            data['Risk_Score'] = risk_score_match.group(1)

        prediction_match = re.search(r'预测类型:\s*([^\(]+)\s*\(ID=(\d+),\s*Prob=([\d.]+)\)', step)
        if prediction_match:
            data['Prediction_Type'] = prediction_match.group(1).strip()
            data['Prediction_Prob'] = prediction_match.group(3)

        if data and 'Token' in data:
            results.append(data)

    # 写入CSV
    if results:
        fieldnames = ['Step', 'Token', 'Token_ID', 'HAD_Score', 'Probe_Score', 'Final_Score',
                      'Evidence_Confidence', 'Risk_Status', 'Consecutive_High_Risk',
                      'Risk_Score', 'Prediction_Type', 'Prediction_Prob']

        with open(output_csv_path, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

        print(f"CSV文件已保存到: {output_csv_path}")

    return results


if __name__ == '__main__':
    # 使用示例
    log_file = 'log.txt'  # 你的日志文件路径

    # 提取为文本格式
    # extract_log_data(log_file, 'extracted_data.txt')

    # 提取为CSV格式
    extract_to_csv(log_file, 'extracted_data.csv')