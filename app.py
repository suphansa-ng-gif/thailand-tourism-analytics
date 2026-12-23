"""Interactive Dashboard for Thailand Tourism Analytics."""
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from tourism_ml import compare_models, classify, FEATURES, LABELS, MODEL_YEAR

st.set_page_config(page_title="Thailand Tourism Analytics", page_icon="🌏", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv(Path(__file__).with_name("thailand_tourism_clean.csv"))

@st.cache_resource
def train_model():
    return compare_models(load_data())

df = load_data()
st.title("Thailand Tourism Analytics")
st.caption("การวิเคราะห์ข้อมูลและสถิติการท่องเที่ยวในประเทศไทย | Mini Project 1")
st.sidebar.header("Filter Data")
year = st.sidebar.selectbox("ปีที่ระบุในชุดข้อมูล", sorted(df.Year.unique(), reverse=True))
options = ["ทั้งหมด"] + sorted(df.loc[df.Year.eq(year),"Province_TH"].unique().tolist())
province = st.sidebar.selectbox("จังหวัด", options)
view = df.loc[df.Year.eq(year)].copy()
if province != "ทั้งหมด":
    view = view.loc[view.Province_TH.eq(province)]
st.info("ข้อมูลแต่ละปีอาจครอบคลุมช่วงเวลาไม่เท่ากัน จึงไม่ควรเปรียบเทียบอัตราการเติบโตข้ามปีโดยตรง")

c1,c2,c3=st.columns(3)
c1.metric("Total Visitors (ครั้ง)",f"{view.Total_Visitors.sum():,.0f}")
c2.metric("Revenue (ล้านบาท)",f"{view.Total_Revenue.sum():,.2f}")
c3.metric("Mean Occupancy Rate",f"{view.Occupancy_Rate.mean():.2f}%")
st.caption("อัตราเข้าพักเฉลี่ยรายจังหวัด ไม่ถ่วงน้ำหนัก")
overview, corr, ml, dataset = st.tabs(["Overview","Correlation","Machine Learning","Dataset"])

with overview:
    st.subheader("จำนวนผู้เยี่ยมเยือนและรายได้")
    a,b=st.columns(2)
    visitors=view.nlargest(10,"Total_Visitors").sort_values("Total_Visitors")
    revenue=view.nlargest(10,"Total_Revenue").sort_values("Total_Revenue")
    a.plotly_chart(px.bar(visitors,x="Total_Visitors",y="Province_TH",orientation="h",
        title="จำนวนผู้เยี่ยมเยือน (ครั้ง)",color_discrete_sequence=["#087E83"]),use_container_width=True)
    b.plotly_chart(px.bar(revenue,x="Total_Revenue",y="Province_TH",orientation="h",
        title="รายได้รวม (ล้านบาท)",color_discrete_sequence=["#277CB2"]),use_container_width=True)
    shares=pd.DataFrame({"ประเภท":["ชาวไทย","ชาวต่างชาติ"],"จำนวน":[view.Thai_Visitors.sum(),view.Foreign_Visitors.sum()]})
    st.plotly_chart(px.pie(shares,names="ประเภท",values="จำนวน",hole=.4,
         color_discrete_sequence=["#087E83","#DDA74C"],title="สัดส่วนผู้เยี่ยมเยือน"),use_container_width=True)
    annual=df.groupby("Year",as_index=False).Total_Visitors.sum()
    st.plotly_chart(px.bar(annual,x=annual.Year.astype(str),y="Total_Visitors",
        title="ผู้เยี่ยมเยือนรวมตามปีที่ระบุ (ครั้ง)", color_discrete_sequence=["#087E83"]),use_container_width=True)
    st.caption("ใช้กราฟนี้สำรวจความแตกต่างของข้อมูลเท่านั้น ไม่ใช้ยืนยันแนวโน้มข้ามปี")

with corr:
    st.subheader("Pearson Correlation")
    variables=["Total_Visitors","Thai_Visitors","Foreign_Visitors","Total_Revenue","Occupancy_Rate"]
    st.caption("คำนวณจากทุกจังหวัดของปีที่เลือก ไม่เปลี่ยนตามตัวกรองจังหวัด")
    data=df.loc[df.Year.eq(year),variables].corr()
    st.plotly_chart(px.imshow(data,text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdBu_r",
        title=f"Correlation Matrix — {year}"),use_container_width=True)
    st.caption("ความสัมพันธ์ทางสถิติไม่ได้ยืนยันเหตุและผล")

with ml:
    st.subheader("Occupancy Level Classification")
    st.caption("โมเดลทั้งหมดใช้ข้อมูลปีที่ระบุ 2025 (77 จังหวัด) ซึ่งเป็นขอบเขตเดียวกับ Notebook ตัวกรองด้านข้างไม่เปลี่ยนโมเดล")
    report=train_model()
    scores=report["results"]
    chosen=report["best_name"]
    best=scores.loc[scores.Model.eq(chosen)].iloc[0]
    a,b,c=st.columns(3)
    a.metric("โมเดลที่เลือก",chosen)
    b.metric("CV Macro F1",f"{best['CV Macro F1']:.3f}")
    c.metric("Test Accuracy",f"{best['Accuracy']:.2%}")
    st.caption("เลือกโมเดลตามค่าเฉลี่ย Macro F1 จาก 5-fold CV เฉพาะชุดฝึก (61 รายการ) แล้วรายงานผลชุดทดสอบ 16 รายการ")
    st.dataframe(scores.style.format({k:"{:.2%}" for k in scores.columns if k!="Model"}),use_container_width=True,hide_index=True)
    metrics=["Accuracy","Macro Precision","Macro Recall","Macro F1"]
    long=scores.melt(id_vars="Model",value_vars=metrics,var_name="Metric",value_name="Score")
    fig=px.bar(long,x="Metric",y="Score",color="Model",barmode="group",text_auto=".1%",
        color_discrete_sequence=["#087E83","#277CB2","#DDA74C"],title="Test metrics (same 16 provinces)")
    fig.update_yaxes(tickformat=".0%",range=[0,1])
    st.plotly_chart(fig,use_container_width=True)
    st.write(f"Baseline Accuracy: **{report['baseline']:.2%}** (สัดส่วนกลุ่มใหญ่สุดในชุดทดสอบ)")
    model_for_matrix=st.selectbox("เลือกโมเดลเพื่อดู Confusion Matrix",scores.Model.tolist(),
        index=scores.Model.tolist().index(chosen))
    matrix=report["matrices"][model_for_matrix]
    st.plotly_chart(px.imshow(matrix,x=LABELS,y=LABELS,text_auto=True,color_continuous_scale="Blues",
        labels={"x":"ผลทำนาย","y":"ค่าจริง","color":"จำนวนจังหวัด"},title=model_for_matrix),use_container_width=True)
    st.warning("ข้อมูลชุดฝึกมีขนาดเล็กและคลาส Low มีน้อย ผลโมเดลใช้ทดลองจำแนกระดับ ไม่ใช่พยากรณ์อัตราเข้าพักในอนาคต")
    st.divider()
    st.subheader("ทดลองทำนายระดับอัตราการเข้าพัก")
    sample=report["data"].loc[report["data"].Province_TH.eq("ราชบุรี")].iloc[0]
    st.caption("ป้อนค่าจากจังหวัดและช่วงเวลาเดียวกัน หน่วยรายได้เป็นล้านบาท ค่าเริ่มต้นคือราชบุรีในชุดข้อมูลที่ระบุปี 2025")
    with st.form("occupancy_prediction"):
        thai=st.number_input("Thai Visitors (ครั้ง)",min_value=0,value=int(sample.Thai_Visitors),step=1)
        foreign=st.number_input("Foreign Visitors (ครั้ง)",min_value=0,value=int(sample.Foreign_Visitors),step=1)
        revenue=st.number_input("Total Revenue (ล้านบาท)",min_value=0.0,value=float(sample.Total_Revenue),step=0.01,format="%.2f")
        do_predict=st.form_submit_button("ทำนายระดับอัตราเข้าพัก",type="primary")
    if do_predict:
        level=classify(report,thai,foreign,revenue)
        descriptions={"Low":"ต่ำกว่า 50%","Medium":"50% ถึงต่ำกว่า 70%","High":"ตั้งแต่ 70% ขึ้นไป"}
        st.success(f"ผลทำนาย: {level} — {descriptions[level]}")
        bounds=report["X_train"]
        values=[thai,foreign,revenue]
        if any(v<bounds[col].min() or v>bounds[col].max() for col,v in zip(FEATURES,values)):
            st.warning("มีตัวแปรอยู่นอกช่วงข้อมูลฝึก ผลทำนายอาจไม่น่าเชื่อถือ")
        st.caption(f"จำแนกด้วย {chosen} ไม่ได้ทำนายเปอร์เซ็นต์ที่แน่นอนหรือช่วงเวลาในอนาคต")

with dataset:
    st.subheader("Dataset")
    st.dataframe(view,use_container_width=True,hide_index=True)
    st.download_button("ดาวน์โหลดข้อมูลตามตัวกรอง CSV",view.to_csv(index=False).encode("utf-8-sig"),
        file_name="tourism_filtered.csv",mime="text/csv")

st.markdown("แหล่งข้อมูล: [Domestic Tourism Statistics — กระทรวงการท่องเที่ยวและกีฬา](https://common.mots.go.th/th/catalogs/domestic-tourism-stats)")
