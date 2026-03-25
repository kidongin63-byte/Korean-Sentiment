# pip install streamlit kiwipiepy scikit-learn transformers torch plotly pandas numpy

import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from kiwipiepy import Kiwi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import pipeline

# -----------------------------
# 기본 설정
# -----------------------------
st.set_page_config(
    page_title="한국어 영화 리뷰 감성 분석기",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 한국어 영화 리뷰 감성 분석기")
st.caption("Streamlit(스트림릿) + Kiwi(키위) + TF-IDF(티에프-아이디에프) / Transformers(트랜스포머스)")

# -----------------------------
# 예시 데이터
# -----------------------------
# 데모용 소형 학습 데이터
# 실제 서비스 수준으로 쓰려면 NSMC 같은 대규모 데이터로 다시 학습하는 것이 좋습니다.
TRAIN_DATA = [
    ("정말 재미있고 감동적인 영화였다", 1),
    ("배우들의 연기가 훌륭하고 몰입감이 좋았다", 1),
    ("스토리가 탄탄하고 마지막까지 좋았다", 1),
    ("음악과 영상미가 아름다워서 만족했다", 1),
    ("시간 가는 줄 모르고 봤다", 1),
    ("올해 본 영화 중 가장 좋았다", 1),
    ("웃음과 감동이 모두 있는 작품", 1),
    ("재관람하고 싶을 정도로 훌륭하다", 1),
    ("연출이 세련되고 배우 케미가 좋다", 1),
    ("전개가 흥미롭고 결말도 만족스럽다", 1),
    ("감정선이 섬세해서 눈물이 났다", 1),
    ("기대 이상으로 재미있었다", 1),
    ("캐릭터가 매력적이고 스토리도 좋다", 1),
    ("긴장감이 유지되어 몰입해서 봤다", 1),
    ("완성도가 높고 여운이 남는다", 1),
    ("최고의 영화였다", 1),
    ("보는 내내 행복했다", 1),
    ("대사가 좋고 메시지가 분명했다", 1),
    ("이 정도면 명작이라고 할 만하다", 1),
    ("유쾌하고 따뜻한 영화였다", 1),

    ("정말 지루하고 시간 아까운 영화였다", 0),
    ("스토리가 엉성하고 개연성이 없다", 0),
    ("연기가 어색해서 몰입이 안 됐다", 0),
    ("기대한 것보다 너무 별로였다", 0),
    ("전개가 느리고 답답했다", 0),
    ("결말이 허무하고 실망스러웠다", 0),
    ("억지 감동만 강요하는 느낌이었다", 0),
    ("다시는 보고 싶지 않은 영화", 0),
    ("캐릭터가 매력 없고 내용도 뻔하다", 0),
    ("영상만 화려하고 내용은 비어 있다", 0),
    ("웃기지도 않고 감동도 없었다", 0),
    ("중간에 끄고 싶을 정도로 재미없었다", 0),
    ("편집이 어수선하고 흐름이 끊긴다", 0),
    ("연출이 산만해서 집중이 안 됐다", 0),
    ("너무 뻔하고 진부한 영화였다", 0),
    ("돈이 아까웠다", 0),
    ("대사가 유치하고 몰입이 깨졌다", 0),
    ("긴장감도 없고 재미도 없었다", 0),
    ("배우만 믿고 봤는데 실망했다", 0),
    ("이해하기 어렵고 지루하기만 했다", 0),
]

EXAMPLE_REVIEWS = [
    "배우들 연기가 너무 좋아서 마지막까지 몰입해서 봤어요",
    "스토리가 너무 뻔하고 지루해서 중간에 졸았어요",
    "영상미는 좋았지만 결말이 아쉬웠어요",
    "웃기고 따뜻해서 가족이랑 보기 좋은 영화였어요",
    "돈이 아까울 정도로 별로였고 다시는 안 볼 것 같아요",
]

STOPWORDS = {
    "하다", "되다", "있다", "없다", "이다", "같다", "보다", "정도", "이번", "영화", "정말", "너무"
}


# -----------------------------
# 전처리
# -----------------------------
@st.cache_resource
def load_kiwi():
    return Kiwi()

kiwi = load_kiwi()

def clean_text(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"[^\w\s가-힣]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def preprocess_text(text: str) -> str:
    text = clean_text(text)
    tokens = []
    for token in kiwi.tokenize(text):
        # 명사(N), 동사(V), 형용사(VA), 부사(MAG), 외국어(SL) 위주 사용
        if token.tag.startswith(("N", "V", "VA", "MAG", "SL")):
            form = token.form.strip()
            if len(form) >= 2 and form not in STOPWORDS:
                tokens.append(form)
    return " ".join(tokens)


# -----------------------------
# TF-IDF 모델
# -----------------------------
@st.cache_resource
def train_tfidf_model():
    df = pd.DataFrame(TRAIN_DATA, columns=["text", "label"])
    df["processed"] = df["text"].apply(preprocess_text)

    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=1
    )
    X = vectorizer.fit_transform(df["processed"])
    y = df["label"].values

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    return vectorizer, model

vectorizer, tfidf_model = train_tfidf_model()


# -----------------------------
# Transformers 모델
# -----------------------------
@st.cache_resource
def load_hf_pipeline():
    # NSMC 기반 한국어 감성 분류 모델
    return pipeline(
        "text-classification",
        model="daekeun-ml/koelectra-small-v3-nsmc",
        tokenizer="daekeun-ml/koelectra-small-v3-nsmc",
        truncation=True
    )

def map_label_to_korean(label: str) -> str:
    label_lower = str(label).lower()
    if "1" in label_lower or "positive" in label_lower or "pos" in label_lower:
        return "긍정"
    return "부정"


# -----------------------------
# 시각화 함수
# -----------------------------
def make_gauge_chart(score: float, label_text: str):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score * 100,
            title={"text": f"신뢰도: {label_text}"},
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"thickness": 0.35},
                "steps": [
                    {"range": [0, 50], "color": "#f8d7da"},
                    {"range": [50, 75], "color": "#fff3cd"},
                    {"range": [75, 100], "color": "#d1e7dd"},
                ],
            },
        )
    )
    fig.update_layout(height=320, margin=dict(l=30, r=30, t=60, b=10))
    return fig

def explain_tfidf(text_processed: str, vectorizer, model, top_k: int = 10):
    X = vectorizer.transform([text_processed])
    feature_names = np.array(vectorizer.get_feature_names_out())
    values = X.toarray()[0]

    present_idx = np.where(values > 0)[0]
    if len(present_idx) == 0:
        return pd.DataFrame(columns=["단어", "기여도", "방향"])

    coefs = model.coef_[0]
    contributions = values[present_idx] * coefs[present_idx]

    df = pd.DataFrame({
        "단어": feature_names[present_idx],
        "기여도": contributions
    })

    # 절대값 기준 상위 단어
    df["abs"] = df["기여도"].abs()
    df = df.sort_values("abs", ascending=False).head(top_k).copy()
    df["방향"] = df["기여도"].apply(lambda x: "긍정 기여" if x >= 0 else "부정 기여")
    df = df.sort_values("기여도")
    return df[["단어", "기여도", "방향"]]


# -----------------------------
# 예시 버튼 동작
# -----------------------------
if "review_text" not in st.session_state:
    st.session_state["review_text"] = ""

st.subheader("리뷰 입력")
st.text_area(
    "영화 리뷰를 입력하세요",
    key="review_text",
    height=150,
    placeholder="예: 배우들 연기가 너무 좋고 결말도 감동적이었어요."
)

model_choice = st.radio(
    "모델 선택",
    ["TF-IDF + 로지스틱 회귀", "Korean Sentiment"],
    horizontal=True
)

analyze = st.button("분석", type="primary", use_container_width=True)

st.markdown("---")
st.subheader("예시 리뷰")
cols = st.columns(5)
for i, example in enumerate(EXAMPLE_REVIEWS):
    if cols[i].button(f"예시 {i+1}", use_container_width=True):
        st.session_state["review_text"] = example
        st.rerun()

# -----------------------------
# 분석 실행
# -----------------------------
if analyze:
    raw_text = st.session_state["review_text"].strip()

    if not raw_text:
        st.warning("리뷰를 먼저 입력해 주세요.")
        st.stop()

    left, right = st.columns([1, 1])

    if model_choice == "TF-IDF + 로지스틱 회귀":
        processed = preprocess_text(raw_text)

        if not processed:
            st.error("전처리 후 남은 단어가 없습니다. 조금 더 구체적으로 입력해 주세요.")
            st.stop()

        X = vectorizer.transform([processed])
        probs = tfidf_model.predict_proba(X)[0]
        pred = int(np.argmax(probs))
        label = "긍정" if pred == 1 else "부정"
        confidence = float(probs[pred])

        with left:
            st.success(f"분석 결과: **{label}**")
            st.plotly_chart(make_gauge_chart(confidence, label), use_container_width=True)

            st.markdown("**전처리 결과**")
            st.code(processed)

        with right:
            explain_df = explain_tfidf(processed, vectorizer, tfidf_model, top_k=10)

            st.markdown("**판단 근거 단어**")
            if explain_df.empty:
                st.info("근거 단어를 추출할 수 없습니다.")
            else:
                fig = px.bar(
                    explain_df,
                    x="기여도",
                    y="단어",
                    color="방향",
                    orientation="h",
                    text="기여도"
                )
                fig.update_layout(height=420, yaxis_title="", xaxis_title="기여도")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(explain_df, use_container_width=True)

    else:
        clf = load_hf_pipeline()
        result = clf(raw_text)[0]

        label = map_label_to_korean(result["label"])
        confidence = float(result["score"])

        with left:
            st.success(f"분석 결과: **{label}**")
            st.plotly_chart(make_gauge_chart(confidence, label), use_container_width=True)

        with right:
            st.markdown("**모델 출력 원본**")
            st.json({
                "label": result["label"],
                "score": round(confidence, 4)
            })

            st.info(
                "Korean Sentiment 모델은 문장 전체 문맥을 더 잘 반영하는 편입니다.\n\n"
                "다만 TF-IDF 모델처럼 단어별 근거를 직접 해석하기는 어렵습니다."
            )

# -----------------------------
# 하단 안내
# -----------------------------
st.markdown("---")
st.markdown(
    """
**사용 팁**
- **TF-IDF + 로지스틱 회귀**: 빠르고, 어떤 단어가 판단에 영향을 줬는지 보기 좋음  
- **Korean Sentiment**: 문맥 반영이 더 자연스러운 편  
- 실제 정확도를 높이려면 **영화 리뷰 학습 데이터(NSMC 등)**로 TF-IDF 모델을 다시 학습하는 것이 좋습니다.
"""
)