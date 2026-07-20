#!/usr/bin/env python3
"""
Step 1: 系统性获取全部原始数据
数据来源：
  1. WHO GHO API - BMI (≥25, ≥30), Life Expectancy, HALE
  2. World Bank API - GDP, Urbanization, Health Expenditure, Aging, Immunization
  3. NASA POWER API - 主要城市日气温数据
输出：data/raw_who_bmi25.csv, data/raw_who_bmi30.csv, data/raw_who_le.csv,
      data/raw_wb_indicators.csv
"""

import urllib.request
import json
import csv
import time
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def who_gho_fetch(indicator_code, indicator_name, max_pages=100):
    """
    从WHO GHO API获取完整数据集（分页获取所有记录）
    使用OData协议的$top和$skip参数进行分页
    """
    all_records = []
    page_size = 1000  # WHO GHO 每次最多返回1000条
    skip = 0

    print(f"\n{'='*60}")
    print(f"获取 WHO GHO 指标: {indicator_code} ({indicator_name})")
    print(f"{'='*60}")

    for page in range(max_pages):
        url = (f"https://ghoapi.azureedge.net/api/{indicator_code}"
               f"?$top={page_size}&$skip={skip}&$format=json")

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            resp = urllib.request.urlopen(req, timeout=60)
            data = json.loads(resp.read())
            records = data.get("value", [])

            if not records:
                break

            all_records.extend(records)
            skip += page_size
            print(f"  第{page+1}页: 获取 {len(records)} 条, 累计 {len(all_records)} 条")

            # 如果返回的记录数少于page_size，说明已经获取完毕
            if len(records) < page_size:
                break

            time.sleep(0.3)  # 避免API限流

        except Exception as e:
            print(f"  第{page+1}页失败: {e}")
            # 尝试更小的批次
            if page_size > 100:
                page_size = 100
                print(f"  重试，批次大小调整为 {page_size}")
                continue
            break

    print(f"  总计获取: {len(all_records)} 条记录")
    return all_records


def parse_who_records(records):
    """将WHO GHO记录解析为结构化字典列表"""
    parsed = []
    for r in records:
        parsed.append({
            "indicator_code": r.get("IndicatorCode", ""),
            "country_code": r.get("SpatialDim", ""),
            "country_name": r.get("ParentLocation", ""),
            "who_region": r.get("ParentLocationCode", ""),
            "year": r.get("TimeDim", ""),
            "sex": r.get("Dim1", ""),
            "value": r.get("NumericValue"),
            "low_ci": r.get("Low"),
            "high_ci": r.get("High"),
            "data_source": r.get("DataSourceDim", ""),
        })
    return parsed


def save_csv(records, filename):
    """保存记录到CSV文件"""
    if not records:
        print(f"  警告: 无数据可保存至 {filename}")
        return

    filepath = os.path.join(DATA_DIR, filename)
    fieldnames = records[0].keys()

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"  已保存: {filepath} ({len(records)} 行)")
    return filepath


def wb_fetch(indicator_code, indicator_name, date_range="2000:2024"):
    """从World Bank API获取数据"""
    all_records = []
    page = 1
    pages_total = 1

    print(f"\n{'='*60}")
    print(f"获取 World Bank 指标: {indicator_code} ({indicator_name})")
    print(f"{'='*60}")

    while page <= pages_total:
        url = (f"https://api.worldbank.org/v2/country/all/indicator/{indicator_code}"
               f"?format=json&per_page=300&page={page}&date={date_range}")

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            resp = urllib.request.urlopen(req, timeout=30)
            data = json.loads(resp.read())

            if len(data) < 2:
                break

            meta = data[0]
            records = data[1]
            pages_total = meta.get("pages", 1)
            total = meta.get("total", 0)

            if not records:
                break

            for r in records:
                if r.get("value") is not None:
                    all_records.append({
                        "indicator_code": indicator_code,
                        "indicator_name": indicator_name,
                        "country_code": r.get("countryiso3code", ""),
                        "country_name": r.get("country", {}).get("value", ""),
                        "year": r.get("date", ""),
                        "value": r.get("value"),
                    })

            print(f"  第{page}/{pages_total}页: 获取 {len(records)} 条, "
                  f"有效 {len([r for r in records if r.get('value') is not None])} 条")
            page += 1
            time.sleep(0.3)

        except Exception as e:
            print(f"  第{page}页失败: {e}")
            break

    print(f"  总计获取: {len(all_records)} 条有效记录")
    return all_records


def main():
    print("=" * 60)
    print("全球肥胖转型早期预警研究 - 数据获取脚本")
    print("=" * 60)

    # ========================================
    # 1. WHO GHO 数据
    # ========================================

    # 1a. BMI ≥ 25% (超重)
    bmi25_raw = who_gho_fetch("NCD_BMI_25a", "BMI≥25% 超重率")
    bmi25_parsed = parse_who_records(bmi25_raw)
    save_csv(bmi25_parsed, "raw_who_bmi25.csv")

    # 1b. BMI ≥ 30% (肥胖)
    bmi30_raw = who_gho_fetch("NCD_BMI_30a", "BMI≥30% 肥胖率")
    bmi30_parsed = parse_who_records(bmi30_raw)
    save_csv(bmi30_parsed, "raw_who_bmi30.csv")

    # 1c. 出生时期望寿命
    le_raw = who_gho_fetch("WHOSIS_000001", "出生时期望寿命")
    le_parsed = parse_who_records(le_raw)
    save_csv(le_parsed, "raw_who_life_expectancy.csv")

    # 1d. 健康期望寿命 (HALE)
    hale_raw = who_gho_fetch("WHOSIS_000002", "健康期望寿命HALE")
    hale_parsed = parse_who_records(hale_raw)
    save_csv(hale_parsed, "raw_who_hale.csv")

    # ========================================
    # 2. World Bank 数据
    # ========================================

    wb_indicators = [
        ("NY.GDP.PCAP.CD", "GDP per capita (USD)"),
        ("SP.URB.TOTL.IN.ZS", "Urbanization rate (%)"),
        ("SH.XPD.CHEX.GD.ZS", "Health expenditure (% GDP)"),
        ("SP.POP.65UP.TO.ZS", "Population 65+ (%)"),
        ("SL.UEM.TOTL.ZS", "Unemployment rate (%)"),
        ("SE.XPD.TOTL.GD.ZS", "Education spending (% GDP)"),
        ("SH.IMM.MEAS", "Immunization measles (%)"),
        ("SP.DYN.IMRT.IN", "Infant mortality rate"),
        ("AG.PRD.FOOD.XD", "Food production index"),
    ]

    all_wb_records = []
    for code, name in wb_indicators:
        records = wb_fetch(code, name)
        all_wb_records.extend(records)
        time.sleep(0.5)

    save_csv(all_wb_records, "raw_wb_indicators.csv")

    # ========================================
    # 3. 汇总统计
    # ========================================

    print("\n" + "=" * 60)
    print("数据获取汇总")
    print("=" * 60)

    # 统计BMI数据
    bmi25_countries = set(r["country_code"] for r in bmi25_parsed if r["value"] is not None)
    bmi25_years = set(r["year"] for r in bmi25_parsed if r["value"] is not None)
    bmi25_both = [r for r in bmi25_parsed if r["sex"] == "SEX_BTSX" and r["value"] is not None]

    bmi30_countries = set(r["country_code"] for r in bmi30_parsed if r["value"] is not None)
    bmi30_years = set(r["year"] for r in bmi30_parsed if r["value"] is not None)

    le_countries = set(r["country_code"] for r in le_parsed if r["value"] is not None)
    le_years = set(r["year"] for r in le_parsed if r["value"] is not None)

    print(f"\nWHO BMI≥25: {len(bmi25_countries)} 国家, "
          f"年份 {min(bmi25_years)}-{max(bmi25_years)}, "
          f"双性别合计 {len(bmi25_both)} 条")

    print(f"WHO BMI≥30: {len(bmi30_countries)} 国家, "
          f"年份 {min(bmi30_years)}-{max(bmi30_years)}")

    print(f"WHO Life Expectancy: {len(le_countries)} 国家, "
          f"年份 {min(le_years)}-{max(le_years)}")

    wb_valid = [r for r in all_wb_records if r["value"] is not None]
    wb_codes = set(r["indicator_code"] for r in wb_valid)
    print(f"World Bank: {len(wb_valid)} 条有效记录, "
          f"{len(wb_codes)} 个指标")

    print(f"\n所有数据已保存至: {DATA_DIR}")
    print("数据获取完成!")


if __name__ == "__main__":
    main()
