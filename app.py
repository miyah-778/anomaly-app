import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Transaction Monitor', layout='wide')

@st.cache_resource
def load_model():
    bundle = joblib.load('model.joblib')
    return bundle['model'], np.asarray(bundle['history_scores']), bundle['features']

try:
    model, history_scores, features = load_model()
    if len(history_scores) == 0 or not np.issubdtype(history_scores.dtype, np.number) or not np.isfinite(history_scores).all():
        raise ValueError('Historical scores are missing or invalid.')
except Exception:
    st.error('Monitoring unavailable: the trained model or historical scores could not be loaded. Contact the app owner; do not treat transactions as cleared.')
    st.stop()

# DEMO ASSUMPTIONS: verify with the source data dictionary before production.
# 999 represents missing ONLY for transactions_last_hour, not every field.
PLACEHOLDERS = {'transactions_last_hour': [999]}
# Count refers to PREVIOUS transactions in the trailing 60 minutes (not current).
# Exactly 60 minutes ago is excluded from this demonstration window.
WINDOW_MINUTES = 60
FIELDS = ['amount', 'customer_typical_amount', 'transactions_last_hour', 'minutes_since_previous', 'account_age_days']
LABELS = ['Amount', 'Customer typical amount', 'Transactions last hour', 'Minutes since previous transaction', 'Account age']

def validate(values):
    errors = []
    for field, label in zip(FIELDS, LABELS):
        value = values.get(field)
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            errors.append(f'{label}: missing or not numeric.')
            continue
        if not np.isfinite(number):
            errors.append(f'{label}: missing or not finite.')
        elif number in PLACEHOLDERS.get(field, []):
            errors.append(f'{label}: {number:g} is a configured missing-value placeholder for this demo.')
        elif number < 0 or (field in FIELDS[:2] and number == 0):
            errors.append(f'{label}: must be positive.' if field in FIELDS[:2] else f'{label}: cannot be negative.')
        elif field in [FIELDS[2], FIELDS[4]] and not number.is_integer():
            errors.append(f'{label}: must be a whole number.')
    # Cross-field consistency: count of PREVIOUS transactions in the last hour.
    # If the most recent previous transaction is within the window, count >= 1.
    # If it is outside the window, count must be 0.
    # Skip consistency rules when either field is already invalid.
    if not errors:
        gap = float(values['minutes_since_previous'])
        count = float(values['transactions_last_hour'])
        if gap < WINDOW_MINUTES and count == 0:
            errors.append('Inconsistent history: previous transaction was within 60 minutes, but the last-hour count is 0. Check timestamps and count in the source system.')
        elif gap >= WINDOW_MINUTES and count > 0:
            errors.append('Inconsistent history: previous transaction was 60 or more minutes ago, but the last-hour count is above 0. Check timestamps and count in the source system.')
    return errors

def score(values):
    amount, typical, last_hour, gap, age = [float(values[k]) for k in FIELDS]
    row = pd.DataFrame([{
        'log_amount': np.log1p(amount), 'amount_ratio': amount / typical,
        'transactions_last_hour': last_hour, 'log_gap': np.log1p(gap), 'log_age': np.log1p(age)
    }])[features]
    if not np.isfinite(row.to_numpy(dtype=float)).all():
        raise ValueError('Feature values are not finite.')
    result = float(-model.score_samples(row)[0])
    if not np.isfinite(result):
        raise ValueError('The model returned an invalid score.')
    return result

def show_result(s, cutoff, prefix=''):
    if s > cutoff:
        st.warning(f'{prefix}NEEDS HUMAN REVIEW (score {s:.3f}, cutoff {cutoff:.3f}). This is unusual activity, not a fraud probability or confirmed fraud. Check transaction details and supporting evidence before taking action.')
    else:
        st.info(f'{prefix}NOT FLAGGED BY MODEL (score {s:.3f}, cutoff {cutoff:.3f}). This does not verify that the transaction is legitimate. Follow normal controls and investigate other warning signs.')

st.title('Transaction Monitor')
st.write('Isolation Forest identifies unusual transactions for human review; it does not determine fraud.')
st.caption('Demo only · Input rules are assumptions, not verified source definitions.')
with st.expander('How are recent transactions counted?'):
    st.write('**Transactions in the last hour** counts earlier transactions only — not the one being checked. For example, if the previous transaction was 30 minutes ago, enter at least 1; if it was 90 minutes ago, enter 0.')
    st.write('For this demo, transactions exactly 60 minutes ago are excluded, and **999** is treated as missing only in this count field. Confirm these conventions against the data dictionary before real-world use.')
pct = st.sidebar.slider('Historical share above cutoff (%)', 1, 10, 4)
cutoff = np.percentile(history_scores, 100 - pct)
st.sidebar.write(f'Score cutoff: **{cutoff:.3f}**')
st.sidebar.caption('Historical threshold, not a guarantee of current review volume or a fraud probability.')

tab1, tab2 = st.tabs(['Check one transaction', 'Live stream'])
with tab1:
    c1, c2 = st.columns(2)
    amount = c1.number_input('Amount ($)', min_value=0.0, value=60.0)
    typical = c1.number_input("Customer's typical amount ($)", min_value=0.0, value=50.0)
    last_hour = c1.number_input('Transactions in the last hour ⓘ', min_value=0, value=1, help='Count PREVIOUS transactions within the past 60 minutes, excluding the current transaction. Example: previous transaction 30 minutes ago → at least 1; 90 minutes ago → 0. This is a demo assumption, not a verified source definition.')
    gap = c2.number_input('Minutes since previous transaction', min_value=0.0, value=30.0, help='Time elapsed since the most recent earlier transaction. Used to check consistency with the previous-transactions count.')
    age = c2.number_input('Account age (days)', min_value=0, value=700)
    if st.button('Score this transaction'):
        values = dict(zip(FIELDS, [amount, typical, last_hour, gap, age]))
        errors = validate(values)
        if errors:
            st.error('NOT SCORED — data issue. Correct the source record and try again: ' + '; '.join(errors))
        else:
            try:
                s = score(values)
                show_result(s, cutoff)
                share = (history_scores < s).mean() * 100
                st.caption(f'More unusual than {share:.0f}% of historical transactions. This percentile is not a fraud probability.')
            except Exception:
                st.error('NOT SCORED — model could not process this record. Verify the source data and contact the app owner; do not treat it as cleared.')

with tab2:
    st.write('Upload a CSV of synthetic transactions to check data quality and score valid records.')
    st.caption('Invalid records are never marked as cleared. This demo does not test for data drift.')
    uploaded = st.file_uploader('Transaction CSV', type=['csv'], help='Required: transaction_id and the five transaction fields. Use the sample below to test validation.')
    st.download_button('Download synthetic test CSV', data=Path('sample_transactions.csv').read_bytes(), file_name='sample_transactions.csv', mime='text/csv')
    speed = st.select_slider('Speed', options=['Slow', 'Medium', 'Fast'], value='Medium')
    pause = {'Slow': 0.5, 'Medium': 0.15, 'Fast': 0.02}[speed]
    if st.button('Start the stream'):
        if uploaded is None:
            st.error('STREAM NOT STARTED — upload a transaction CSV first. No records were scored.')
            st.stop()
        try:
            # Keep IDs as text; retain missing values for per-record validation.
            stream = pd.read_csv(uploaded, dtype={'transaction_id': str})
        except (OSError, ValueError, pd.errors.ParserError, UnicodeError):
            st.error('STREAM NOT STARTED — CSV is unreadable. Check the file format and upload it again. No records were scored.')
            st.stop()
        if stream.empty:
            st.error('STREAM NOT STARTED — the CSV contains no transactions. Upload a nonempty file.')
            st.stop()
        required = FIELDS + ['transaction_id']
        missing = [c for c in required if c not in stream.columns]
        if missing:
            st.error('STREAM NOT STARTED — missing columns: ' + ', '.join(missing) + '. Fix the CSV and retry. No records were scored.')
            st.stop()
        ids = stream['transaction_id'].astype('string')
        if ids.isna().any() or ids.str.strip().eq('').any() or ids.duplicated().any():
            st.error('STREAM NOT STARTED — transaction IDs must be present and unique. Correct the file and retry.')
            st.stop()
        flagged, unscored, checked = [], [], 0
        box, counts = st.empty(), st.empty()
        for i, r in stream.iterrows():
            values = r.to_dict()
            errors = validate(values)
            if errors:
                unscored.append({'transaction_id': r['transaction_id'], 'reason': '; '.join(errors), **{f: r[f] for f in FIELDS}})
                box.error(f"{r['transaction_id']}: NOT SCORED — " + '; '.join(errors) + ' Correct the source record and resubmit; escalate unresolved cases.')
            else:
                try:
                    s = score(values)
                    checked += 1
                    if s > cutoff:
                        flagged.append({'transaction_id': r['transaction_id'], 'amount': r['amount'], 'score': round(s, 3)})
                    with box.container():
                        show_result(s, cutoff, prefix=f"{r['transaction_id']}: ")
                except Exception:
                    unscored.append({'transaction_id': r['transaction_id'], 'reason': 'Model scoring error; contact app owner', **{f: r[f] for f in FIELDS}})
                    box.error(f"{r['transaction_id']}: NOT SCORED — model error. Escalate for manual review and contact the app owner.")
            counts.write(f'Processed {i + 1} of {len(stream)} | Scored: {checked} | Flagged: {len(flagged)} | Not scored: {len(unscored)}')
            time.sleep(pause)
        st.subheader('Batch results')
        a, b, c = st.columns(3)
        a.metric('Scored', checked)
        b.metric('Needs review', len(flagged))
        c.metric('Not scored', len(unscored))
        if flagged:
            st.write('**Transactions flagged for human review**')
            st.dataframe(pd.DataFrame(flagged), hide_index=True)
        if unscored:
            st.error(f'{len(unscored)} transaction(s) were not scored. Correct and resubmit these records; escalate unresolved cases for manual review.')
            rejected = pd.DataFrame(unscored)
            st.dataframe(rejected, hide_index=True)
            st.download_button('Download rejected records with reasons', rejected.to_csv(index=False).encode('utf-8'), file_name='rejected_transactions.csv', mime='text/csv')
        st.info(f'Finished: {checked} scored, {len(flagged)} flagged, {len(unscored)} not scored. No unscored record is treated as cleared.')
