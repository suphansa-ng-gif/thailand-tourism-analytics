
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Thailand Tourism Analytics",
    page_icon="🌏",
    layout="wide"
)

# =====================================
# 2. LOAD DATASET
# =====================================

@st.cache_data
def load_data():
    path = Path(__file__).parent / "thailand_tourism_clean.csv"
    return pd.read_csv(path)

df = load_data()

# =====================================
# 3. SIDEBAR FILTERS
# =====================================

st.sidebar.title("🌏 Tourism Analytics")
st.sidebar.header("Filter Data")

years = sorted(df["Year"].unique())

year = st.sidebar.selectbox(
    "Select Year",
    years,
    index=years.index(2024) if 2024 in years else 0
)

provinces = ["All Provinces"] + sorted(
    df["Province"].unique().tolist()
)

province = st.sidebar.selectbox(
    "Select Province",
    provinces
)

data = df[df["Year"] == year].copy()

if province != "All Provinces":
    data = data[data["Province"] == province]

st.sidebar.markdown("---")
st.sidebar.info(
    "Mini Project 1\n\n"
    "Data Visualization and Analytics"
)

# =====================================
# 4. DASHBOARD HEADER
# =====================================

st.title("🌏 Thailand Tourism Analytics")

st.markdown(
    "### การวิเคราะห์ข้อมูลและสถิติการท่องเที่ยวในประเทศไทย"
)

st.caption(f"Year: {year} | Province: {province}")

st.warning(
    "ข้อมูลแต่ละปีอาจครอบคลุมช่วงเวลาไม่เท่ากัน "
    "จึงไม่ควรเปรียบเทียบอัตราการเติบโตระหว่างปีโดยตรง"
)

# =====================================
# 5. KPI METRICS
# =====================================

visitors = data["Total_Visitors"].sum()
revenue = data["Total_Revenue"].sum()
occupancy = data["Occupancy_Rate"].mean()

col1, col2, col3 = st.columns(3)

col1.metric(
    "👥 Total Visitors",
    f"{visitors:,.0f}"
)

col2.metric(
    "💰 Revenue (Million Baht)",
    f"{revenue:,.2f}"
)

col3.metric(
    "🏨 Mean Occupancy Rate",
    f"{occupancy:.2f}%"
)

st.divider()

# =====================================
# 6. DASHBOARD TABS
# =====================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "📈 Correlation",
    "🤖 Machine Learning",
    "📋 Dataset"
])

# =====================================
# 7. OVERVIEW
# =====================================

with tab1:

    st.subheader("Tourism Overview")

    left, right = st.columns(2)

    with left:

        top_visitors = data.nlargest(
            10, "Total_Visitors"
        )

        fig1 = px.bar(
            top_visitors,
            x="Total_Visitors",
            y="Province",
            orientation="h",
            title="Top Provinces by Visitors",
            color="Total_Visitors",
            color_continuous_scale="Blues"
        )

        fig1.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(fig1)

    with right:

        top_revenue = data.nlargest(
            10, "Total_Revenue"
        )

        fig2 = px.bar(
            top_revenue,
            x="Total_Revenue",
            y="Province",
            orientation="h",
            title="Top Provinces by Revenue",
            color="Total_Revenue",
            color_continuous_scale="Greens"
        )

        fig2.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(fig2)

    left2, right2 = st.columns(2)

    with left2:

        fig3 = px.pie(
            names=[
                "Thai Visitors",
                "Foreign Visitors"
            ],
            values=[
                data["Thai_Visitors"].sum(),
                data["Foreign_Visitors"].sum()
            ],
            hole=0.5,
            title="Visitor Distribution",
            color_discrete_sequence=[
                "#2563eb",
                "#f59e0b"
            ]
        )

        st.plotly_chart(fig3)

    with right2:

        top_occupancy = data.nlargest(
            10, "Occupancy_Rate"
        )

        fig4 = px.bar(
            top_occupancy,
            x="Province",
            y="Occupancy_Rate",
            title="Top Provinces by Occupancy",
            color="Occupancy_Rate",
            color_continuous_scale="Oranges"
        )

        st.plotly_chart(fig4)

# =====================================
# 8. CORRELATION ANALYSIS
# =====================================

with tab2:

    st.subheader("Correlation Analysis")

    st.caption(
        "วิเคราะห์ความสัมพันธ์ระหว่างจังหวัดทั้งหมดในปีที่เลือก"
    )

    correlation_data = df[
        df["Year"] == year
    ][[
        "Total_Visitors",
        "Thai_Visitors",
        "Foreign_Visitors",
        "Total_Revenue",
        "Occupancy_Rate"
    ]]

    corr = correlation_data.corr()

    fig5 = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"Tourism Correlation - {year}"
    )

    st.plotly_chart(fig5)

    st.info(
        "ผลการวิเคราะห์ปี 2025 พบว่าจำนวนผู้เยี่ยมเยือน"
        "ชาวต่างชาติมีความสัมพันธ์กับรายได้รวม "
        "โดยมีค่า Correlation เท่ากับ 0.97 "
        "แต่ไม่ได้ยืนยันความเป็นเหตุและผล"
    )

# =====================================
# 9. MACHINE LEARNING RESULTS
# =====================================

with tab3:

    st.subheader("Decision Tree Classification")

    st.caption(
        "ผลการทดลองจาก Google Colab "
        "โดยใช้ชุดข้อมูลปี 2025"
    )

    m1, m2, m3 = st.columns(3)

    m1.metric("Model Accuracy", "62.50%")
    m2.metric("Training Samples", "61")
    m3.metric("Testing Samples", "16")

    cm = [
        [0, 1, 1],
        [0, 4, 4],
        [0, 0, 6]
    ]

    labels = ["Low", "Medium", "High"]

    fig6 = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Decision Tree Confusion Matrix",
        labels={
            "x": "Predicted Level",
            "y": "Actual Level",
            "color": "Count"
        }
    )

    st.plotly_chart(fig6)

    st.markdown("""
    **Model Summary**

    - Algorithm: Decision Tree
    - Train/Test Split: 80/20
    - Correct Predictions: 10
    - Incorrect Predictions: 6
    - Accuracy: 62.50%
    """)

    st.warning(
        "โมเดลมีข้อจำกัดด้านจำนวนข้อมูลและความไม่สมดุล"
        "ของแต่ละกลุ่ม โดยไม่สามารถจำแนกกลุ่ม Low "
        "ได้ถูกต้องในชุดทดสอบนี้"
    )

# =====================================
# 10. DATA TABLE AND DOWNLOAD
# =====================================

with tab4:

    st.subheader("Tourism Dataset")

    st.write(f"Total Records: {len(data)}")

    st.dataframe(data, hide_index=True)

    csv = data.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download Filtered Dataset",
        data=csv,
        file_name=f"tourism_{year}.csv",
        mime="text/csv"
    )

    st.subheader("Data Quality")

    st.markdown("""
    - Original Records: 231
    - Missing Values: 0
    - Duplicate Records: 0
    - Inconsistent Visitor Records: 1
    - Inconsistent Revenue Records: 22
    - Maximum Revenue Difference: 12.04 Million Baht
    """)

# =====================================
# 11. FOOTER
# =====================================

st.divider()

st.caption(
    "Data Source: Ministry of Tourism and Sports, Thailand"
)

st.caption(
    "Thailand Tourism Analytics | "
    "Mini Project 1: Data Visualization and Analytics"
)
