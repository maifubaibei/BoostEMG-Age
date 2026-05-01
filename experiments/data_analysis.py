#!/usr/bin/env python3
"""
Birmingham Biomechanics Hand Modeling Dataset (BHaM) Analysis Tool
用于分析数据集并准备论文审查的工具
"""

import h5py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

class BHAMDatasetAnalyzer:
    """BHaM数据集分析类"""

    def __init__(self, base_path="F:/bham-biomechanics/bham-biomechanics-hand-modeling-dataset"):
        self.base_path = Path(base_path)
        self.hdf5_path = self.base_path / "BiomechanicsDataset.hdf5"
        self.pop_hdf5_path = self.base_path / "PopulationDataset.hdf5"

    def load_demographics(self):
        """加载人口统计数据"""
        demo_path = self.base_path / "Demographics.csv"
        df = pd.read_csv(demo_path)
        print(f"[OK] Loaded demographics data: {len(df)} participants")
        return df

    def load_hand_measurements(self):
        """加载手部测量数据"""
        meas_path = self.base_path / "HandImageMeasurements.csv"
        df = pd.read_csv(meas_path)
        print(f"[OK] Loaded hand measurements: {len(df)} records, {len(df.columns)-1} parameters")
        return df

    def load_mhq_data(self):
        """加载密歇根手部问卷数据"""
        mhq_path = self.base_path / "MichiganHandFunction.csv"
        df = pd.read_csv(mhq_path)
        print(f"[OK] Loaded MHQ data: {len(df)} records")
        return df

    def analyze_hdf5_structure(self):
        """分析HDF5文件结构"""
        print("\n" + "="*60)
        print("HDF5 文件结构分析")
        print("="*60)

        with h5py.File(self.hdf5_path, 'r') as f:
            participants = list(f.keys())
            print(f"\n参与者数量: {len(participants)}")
            print(f"参与者ID范围: {participants[0]} 到 {participants[-1]}")

            # 分析第一个参与者的数据结构
            first_participant = participants[0]
            print(f"\n参与者 {first_participant} 的数据结构:")

            def print_structure(name, obj, indent=0):
                prefix = "  " * indent
                if isinstance(obj, h5py.Dataset):
                    print(f"{prefix}├─ Dataset: {name.split('/')[-1]}")
                    print(f"{prefix}   Shape: {obj.shape}, Dtype: {obj.dtype}")
                elif isinstance(obj, h5py.Group):
                    print(f"{prefix}├─ Group: {name.split('/')[-1]} ({len(obj.keys())} items)")

            f[first_participant].visititems(lambda name, obj: print_structure(name, obj, 1))

    def get_participant_list(self):
        """获取参与者列表"""
        with h5py.File(self.hdf5_path, 'r') as f:
            return list(f.keys())

    def analyze_demographics_summary(self, df_demo):
        """分析人口统计摘要"""
        print("\n" + "="*60)
        print("人口统计分析")
        print("="*60)

        # 基本信息
        print(f"\n总参与者数: {len(df_demo)}")
        print(f"平均年龄: {df_demo['Age'].mean():.1f} ± {df_demo['Age'].std():.1f} 岁")
        print(f"年龄范围: {df_demo['Age'].min()} - {df_demo['Age'].max()} 岁")

        # 性别分布
        print(f"\n性别分布:")
        sex_counts = df_demo['Sex'].value_counts()
        for sex, count in sex_counts.items():
            print(f"  {sex}: {count} ({count/len(df_demo)*100:.1f}%)")

        # 利手分布
        print(f"\n利手分布:")
        hand_counts = df_demo['Dominant_Hand'].value_counts()
        for hand, count in hand_counts.items():
            print(f"  {hand}: {count} ({count/len(df_demo)*100:.1f}%)")

        # 种族分布
        print(f"\n种族/民族分布:")
        race_counts = df_demo['Race_Ethnicity'].value_counts()
        for race, count in race_counts.head(5).items():
            print(f"  {race}: {count} ({count/len(df_demo)*100:.1f}%)")

        # 握力统计
        print(f"\n握力统计:")
        print(f"  平均握力: {df_demo['Grip_Strength_N'].mean():.1f} N")
        print(f"  握力范围: {df_demo['Grip_Strength_N'].min():.1f} - {df_demo['Grip_Strength_N'].max():.1f} N")
        print(f"  男性平均握力: {df_demo[df_demo['Sex']=='Male']['Grip_Strength_N'].mean():.1f} N")
        print(f"  女性平均握力: {df_demo[df_demo['Sex']=='Female']['Grip_Strength_N'].mean():.1f} N")

    def analyze_mhq_scores(self, df_mhq):
        """分析MHQ评分"""
        print("\n" + "="*60)
        print("密歇根手部问卷 (MHQ) 分析")
        print("="*60)

        # 总体评分
        if 'Overall MHQ' in df_mhq.columns:
            print(f"\n总体MHQ评分:")
            overall = df_mhq['Overall MHQ'].dropna()
            print(f"  平均分: {overall.mean():.1f} ± {overall.std():.1f}")
            print(f"  范围: {overall.min():.1f} - {overall.max():.1f}")

        # 功能评分
        if 'Function (score)' in df_mhq.columns:
            print(f"\n功能评分:")
            func = df_mhq['Function (score)'].dropna()
            print(f"  平均分: {func.mean():.1f} ± {func.std():.1f}")

        # 疼痛评分
        if 'Pain (score)' in df_mhq.columns:
            print(f"\n疼痛评分:")
            pain = df_mhq['Pain (score)'].dropna()
            print(f"  平均分: {pain.mean():.1f} ± {pain.std():.1f}")

    def create_age_groups(self, df_demo):
        """创建年龄组"""
        bins = [17, 30, 40, 50, 60, 90]
        labels = ['18-29', '30-39', '40-49', '50-59', '60+']
        df_demo['Age_Group'] = pd.cut(df_demo['Age'], bins=bins, labels=labels)
        return df_demo

    def compare_age_groups(self, df_demo, df_mhq):
        """比较年龄组间的差异"""
        print("\n" + "="*60)
        print("年龄组比较分析")
        print("="*60)

        # 合并数据
        df_merged = pd.merge(df_demo, df_mhq, on='PublishID')
        df_merged = self.create_age_groups(df_merged)

        print("\n年龄组握力比较:")
        for group in df_merged['Age_Group'].cat.categories:
            group_data = df_merged[df_merged['Age_Group'] == group]
            if len(group_data) > 0 and 'Grip_Strength_N' in group_data.columns:
                grip = group_data['Grip_Strength_N'].dropna()
                if len(grip) > 0:
                    print(f"  {group}: {grip.mean():.1f} ± {grip.std():.1f} N (n={len(grip)})")

    def generate_paper_review_checklist(self):
        """生成论文审查清单"""
        checklist = {
            "study_design": {
                "研究问题是否明确": False,
                "假设是否清晰": False,
                "研究设计是否恰当": False,
                "样本量是否充足": False,
                "纳入/排除标准是否合理": False
            },
            "data_usage": {
                "数据集描述是否准确": False,
                "是否使用了适当的数据子集": False,
                "数据预处理是否恰当": False,
                "是否充分利用多维数据": False,
                "是否结合人口统计数据": False
            },
            "methodology": {
                "统计方法是否恰当": False,
                "是否控制混杂因素": False,
                "信号处理方法是否标准": False,
                "参数设置是否明确": False,
                "方法学描述是否详细": False
            },
            "results": {
                "结果是否清晰呈现": False,
                "图表是否恰当": False,
                "统计显著性是否正确报告": False,
                "效应量是否报告": False,
                "置信区间是否提供": False
            },
            "discussion": {
                "是否充分解释结果": False,
                "是否与已有文献对比": False,
                "局限性是否讨论": False,
                "临床意义是否明确": False,
                "结论是否基于结果": False
            }
        }
        return checklist

    def export_participant_summary(self, output_path="participant_summary.json"):
        """导出参与者摘要信息"""
        df_demo = self.load_demographics()
        df_mhq = self.load_mhq_data()

        summary = {
            "dataset_name": "Birmingham Biomechanics Hand Modeling Dataset",
            "version": "2024-02",
            "total_participants": len(df_demo),
            "age_range": [int(df_demo['Age'].min()), int(df_demo['Age'].max())],
            "mean_age": float(df_demo['Age'].mean()),
            "sex_distribution": df_demo['Sex'].value_counts().to_dict(),
            "handedness": df_demo['Dominant_Hand'].value_counts().to_dict(),
            "data_types": {
                "biomechanics": "EMG, Forces, Joint Angles",
                "demographics": "Age, Sex, Anthropometrics",
                "questionnaires": "Michigan Hand Questionnaire",
                "models": "OpenSim scaled models"
            },
            "participant_ids": df_demo['PublishID'].tolist()
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"[OK] Participant summary exported to: {output_path}")
        return summary

    def suggest_research_topics(self):
        """建议研究主题"""
        topics = [
            {
                "topic": "年龄相关的手部功能变化",
                "research_questions": [
                    "握力随年龄下降的规律是什么？",
                    "EMG激活模式如何随年龄变化？",
                    "男性和女性的年龄相关变化是否不同？"
                ],
                "suggested_methods": [
                    "回归分析握力与年龄关系",
                    "比较不同年龄组EMG特征",
                    "性别分层分析"
                ],
                "potential_journals": [
                    "Journal of Gerontology",
                    "Age and Ageing",
                    "Clinical Biomechanics"
                ]
            },
            {
                "topic": "利手vs非利手生物力学差异",
                "research_questions": [
                    "优势手和非优势手握力差异多大？",
                    "EMG激活模式是否有侧性化？",
                    "关节活动范围是否存在差异？"
                ],
                "suggested_methods": [
                    "配对t检验",
                    "侧性化指数计算",
                    "优势手-非优势手相关性分析"
                ],
                "potential_journals": [
                    "Laterality",
                    "Brain and Cognition",
                    "Journal of Neurophysiology"
                ]
            },
            {
                "topic": "MHQ评分与生物力学参数的关系",
                "research_questions": [
                    "自评功能与客观测量是否相关？",
                    "疼痛评分是否影响握力？",
                    "问卷能否预测生物力学表现？"
                ],
                "suggested_methods": [
                    "相关分析",
                    "多变量回归",
                    "预测模型构建"
                ],
                "potential_journals": [
                    "Quality of Life Research",
                    "Journal of Hand Therapy",
                    "Archives of Physical Medicine"
                ]
            }
        ]

        print("\n" + "="*60)
        print("建议的研究主题")
        print("="*60)

        for i, topic in enumerate(topics, 1):
            print(f"\n{i}. {topic['topic']}")
            print(f"   研究问题:")
            for q in topic['research_questions']:
                print(f"   • {q}")
            print(f"   建议方法:")
            for m in topic['suggested_methods']:
                print(f"   • {m}")
            print(f"   潜在期刊:")
            for j in topic['potential_journals']:
                print(f"   • {j}")

        return topics


def main():
    """主函数"""
    print("="*60)
    print("BHaM Dataset Analysis Tool")
    print("="*60)

    # 初始化分析器
    analyzer = BHAMDatasetAnalyzer()

    # 加载数据
    df_demo = analyzer.load_demographics()
    df_meas = analyzer.load_hand_measurements()
    df_mhq = analyzer.load_mhq_data()

    # 分析HDF5结构
    analyzer.analyze_hdf5_structure()

    # 人口统计分析
    analyzer.analyze_demographics_summary(df_demo)

    # MHQ分析
    analyzer.analyze_mhq_scores(df_mhq)

    # 年龄组比较
    analyzer.compare_age_groups(df_demo, df_mhq)

    # 建议研究主题
    analyzer.suggest_research_topics()

    # 导出摘要
    analyzer.export_participant_summary()

    # 生成审查清单
    checklist = analyzer.generate_paper_review_checklist()

    print("\n" + "="*60)
    print("论文审查清单已生成")
    print("="*60)
    print("使用 checklist 对象查看完整的审查清单")

    return {
        "analyzer": analyzer,
        "demographics": df_demo,
        "measurements": df_meas,
        "mhq": df_mhq,
        "checklist": checklist
    }


if __name__ == "__main__":
    results = main()
