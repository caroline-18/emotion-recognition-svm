"""EmotiSense: portfolio demonstration of saved text classification model."""
from pathlib import Path
import warnings
import joblib
import pandas as pd
import streamlit as st
import sklearn
from emotion_core import analyze

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='EmotiSense | Text Emotion Analytics', page_icon='💬', layout='wide')
st.markdown('''<style>
.block-container{max-width:1160px;padding-top:2rem;padding-bottom:3rem}
.hero{background:linear-gradient(120deg,#211d3d,#514781);border:1px solid #7565a6;border-radius:20px;padding:2.2rem;margin-bottom:1.2rem;color:#fff}
.hero small{letter-spacing:.16em;font-weight:700;color:#d4c7ff;font-size:.72rem}
.hero h1{font-size:clamp(1.9rem,4vw,3rem);color:#fff;letter-spacing:-.04em;line-height:1.15;margin:.6rem 0;padding:0}
.hero p{color:#e4dcfa;margin:0;max-width:760px;font-size:1.05rem}
[data-testid="stMetric"]{border-radius:14px;padding:1rem}
[data-testid="stSidebar"]{border-right:1px solid rgba(128,128,128,.17)}
.stButton button,.stDownloadButton button{border-radius:10px}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    # Only load trusted, repository-controlled pickle files, never user uploads.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = joblib.load(ROOT/'models'/'emotion_classifier.pkl')
        vectorizer = joblib.load(ROOT/'models'/'tfidf_vectorizer.pkl')
    mismatch = [w for w in caught if w.category.__name__ == 'InconsistentVersionWarning' or 'Trying to unpickle estimator' in str(w.message)]
    if mismatch:
        versions = sorted({str(getattr(w.message,'original_sklearn_version','unknown')) for w in mismatch})
        raise RuntimeError('Saved scikit-learn version mismatch: '+', '.join(versions)+'. Match requirements.txt to the original training environment.')
    if not hasattr(model,'classes_') or not callable(getattr(model,'predict',None)):
        raise ValueError('The classifier does not provide the expected classification interface.')
    analyze(model, vectorizer, ['A simple example sentence.'])
    return model, vectorizer

st.sidebar.title('EmotiSense')
st.sidebar.caption('NLP • SVM • Research demonstration')
page = st.sidebar.radio('Workspace',['Text Analyzer','Compare Texts','Explainable NLP','Model Performance','Methodology'])
st.sidebar.divider()
st.sidebar.caption('No webcam or external AI API. Text is processed on the hosting server. Use fictional or non-sensitive text only.')
st.sidebar.markdown('[View source on GitHub](https://github.com/caroline-18/Emotion-Recognition-SVM)')
st.markdown('''<div class="hero"><small>EMOTISENSE / LANGUAGE INTELLIGENCE</small><h1>Discover emotions expressed in words.</h1><p>Explore text classification with TF-IDF and a trained machine learning classifier. Understand the vocabulary and model outputs behind each prediction.</p></div>''',unsafe_allow_html=True)

try:
    model, vectorizer = load_artifacts()
except Exception as exc:
    st.error('Could not initialize the saved model. Check the original training dependencies and artifact paths.')
    st.code(f'{type(exc).__name__}: {exc}')
    st.caption(f'Installed scikit-learn: {sklearn.__version__}')
    st.stop()

classes = [str(c) for c in model.classes_]
for col,(label,value) in zip(st.columns(3), [('Classifier',type(model).__name__),('Supported classes',str(len(classes))),('Feature extraction','TF-IDF')]):
    col.metric(label,value,border=True)
st.caption('Research demo • Labels reflect learned text patterns, not a person’s internal emotional state. Scores may be uncalibrated.')

EXAMPLES = {'Joy example':'I finally finished my project and I am thrilled with the result.', 'Sadness example':'I miss the days when we spent time together.', 'Anger example':'I am frustrated that nobody listened to my concerns.', 'Fear example':'I am nervous about what might happen tomorrow.', 'Surprise example':'I never expected to receive such wonderful news.'}

def render_result(result):
    if result['matched'] == 0:
        st.warning('No recognized vocabulary features. This prediction is not informative.')
    st.metric('Predicted model label',result['label'],border=True)
    if result['scores'] is not None:
        st.subheader('Classifier scores')
        st.caption(result['score_type'] + ' • The predicted label comes from model.predict().')
        st.bar_chart(result['scores'].set_index('Class')['Score'])
        st.dataframe(result['scores'],hide_index=True)
    else:
        st.info('This estimator does not expose comparable per-class scores.')
    st.subheader('Recognized text features')
    st.caption('TF-IDF weights measure feature representation, not signed causal contributions to the prediction.')
    if not result['features'].empty:
        st.bar_chart(result['features'].set_index('Feature')['TF-IDF weight'])
        st.dataframe(result['features'],hide_index=True)
    else:
        st.info('No recognized tokens in the fitted vocabulary.')

if page == 'Text Analyzer':
    st.header('Analyze text')
    if st.session_state.pop('clear_on_next', False) or 'analysis_text' not in st.session_state:
        st.session_state.analysis_text = ''
    c1,c2 = st.columns([3,1])
    example = c1.selectbox('Try a fictional example',list(EXAMPLES))
    if c2.button('Use example'):
        st.session_state.analysis_text = EXAMPLES[example]
        st.session_state.pop('last_analysis',None)
    with st.form('analyze_form'):
        text = st.text_area('Enter text',key='analysis_text',height=155,max_chars=5000,placeholder='Type or paste a sentence…')
        submit = st.form_submit_button('Analyze emotion',type='primary')
    if submit:
        try:
            st.session_state.last_analysis = analyze(model,vectorizer,[text])[0]
        except ValueError as exc:
            st.session_state.pop('last_analysis',None); st.warning(str(exc))
        except Exception as exc:
            st.session_state.pop('last_analysis',None); st.error(f'Inference failed: {type(exc).__name__}. Check model compatibility.')
    if 'last_analysis' in st.session_state:
        result = st.session_state.last_analysis
        st.caption('Result for the last submitted text.')
        render_result(result)
    if st.button('Clear analysis'):
        st.session_state.pop('last_analysis',None)
        st.session_state['clear_on_next'] = True
        st.rerun()

elif page == 'Compare Texts':
    st.header('Compare text samples')
    st.caption('Enter up to 30 fictional or non-sensitive samples, one per line.')
    with st.form('compare_form'):
        samples = st.text_area('Text samples',value='\n'.join(list(EXAMPLES.values())[:3]),height=200,max_chars=30000)
        submit = st.form_submit_button('Compare samples',type='primary')
    if submit:
        try:
            lines = [s.strip() for s in samples.splitlines() if s.strip()]
            if not 1<=len(lines)<=30: raise ValueError('Enter 1–30 nonempty lines.')
            results = analyze(model,vectorizer,lines)
            st.session_state.comparison = pd.DataFrame([{'Sample':i+1,'Text':r['text'],'Predicted label':r['label'],'Recognized features':r['matched']} for i,r in enumerate(results)])
        except ValueError as exc:
            st.session_state.pop('comparison',None); st.warning(str(exc))
        except Exception as exc:
            st.session_state.pop('comparison',None); st.error(f'Inference failed: {type(exc).__name__}.')
    if 'comparison' in st.session_state:
        df=st.session_state.comparison
        st.dataframe(df,hide_index=True)
        st.bar_chart(df['Predicted label'].value_counts())
        # Prevent formula execution in spreadsheet programs when opening exported text.
        export=df.copy()
        for col in ['Text','Predicted label']:
            export[col]=export[col].map(lambda s: "'"+s if s.lstrip().startswith(('=','+','-','@')) or s.startswith(('\t','\r')) else s)
        st.download_button('Download comparison CSV',export.to_csv(index=False).encode('utf-8'),'emotisense-comparison.csv','text/csv')
        if st.button('Clear comparison'):
            st.session_state.pop('comparison',None); st.rerun()

elif page == 'Explainable NLP':
    st.header('Inside the text representation')
    st.write('The fitted TF-IDF vectorizer converts text to a sparse feature vector. Higher weights do not necessarily imply stronger influence on a class.')
    st.metric('Fitted vocabulary size',f'{len(vectorizer.vocabulary_):,}')
    st.write('Actual classifier labels:', ', '.join(classes))
    st.write('N-gram range:',str(getattr(vectorizer,'ngram_range','Not exposed')))
    result=st.session_state.get('last_analysis')
    if result:
        st.dataframe(result['features'],hide_index=True)
        if not result['features'].empty: st.bar_chart(result['features'].set_index('Feature')['TF-IDF weight'])
    else: st.info('Analyze a text sample first to inspect its features.')

elif page == 'Model Performance':
    st.header('Original research evaluation')
    st.metric('Reported accuracy (README)','~83%')
    st.caption('Reported by the original research README; not independently recomputed for this deployment.')
    path=ROOT/'results'/'figures'/'confusion_matrix.png'
    if path.is_file(): st.image(str(path),caption='Confusion matrix from the original repository')
    else: st.info('Original confusion matrix image not found.')
    st.write('See the research notebook for the original split, preprocessing, class balancing and evaluation. This app does not calculate held-out metrics from an unknown split.')
    st.markdown('[Original research notebook](https://github.com/caroline-18/Emotion-Recognition-SVM/blob/main/notebooks/emotion_recognition_svm.ipynb)')

else:
    st.header('Research methodology')
    st.markdown('**Original research:** preprocessing, TF-IDF, class imbalance handling with SMOTE, supervised SVM classification and evaluation (as described in the README).')
    st.markdown('**Deployment pipeline:** raw text → fitted TF-IDF vectorizer → saved classifier → predicted label and available model scores.')
    st.caption('This demo follows the existing src/app.py inference path; it does not add external NLTK preprocessing because the exact training-time transformation has not been verified.')
    st.write('Supported labels:',', '.join(classes))
    st.write('Limitations: ambiguous language, sarcasm, unfamiliar vocabulary, domain shift, label imbalance and potential score miscalibration. This is not a diagnostic tool or a tool for assessing people in employment or other high-stakes contexts.')
    st.caption(f'Runtime scikit-learn version: {sklearn.__version__}')
