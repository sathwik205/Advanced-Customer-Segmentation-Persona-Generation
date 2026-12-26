import importlib
import json
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from streamlit.testing.v1 import AppTest

import customer_segmentation_project as csp
from customer_segmentation_project import process_single_file


def make_transactions(customer_ids):
    """One row per entry; each customer's details are derivable from their ID."""
    details = {
        'zoe': (61, 'Female', 90000, 'Pune'),
        'adam': (25, 'Male', 30000, 'Delhi'),
        'mia': (42, 'Other', 55000, 'Mumbai'),
        None: (99, 'Male', 1, 'Nowhere'),
    }
    rows = [
        (f'TX{i}', cid, '2024-01-01', 10.0, *details[cid])
        for i, cid in enumerate(customer_ids)
    ]
    return pd.DataFrame(rows, columns=[
        'transaction_id', 'customer_id', 'purchased_at', 'amount',
        'age', 'gender', 'income', 'city',
    ])


EXPECTED = {
    'zoe': [61, 'Female', 90000, 'Pune'],
    'adam': [25, 'Male', 30000, 'Delhi'],
    'mia': [42, 'Other', 55000, 'Mumbai'],
}


def profiles(customers):
    cols = ['age', 'gender', 'income', 'city']
    return {r['customer_id']: [r[c] for c in cols] for r in customers.to_dict('records')}


def test_details_stay_with_their_customer_when_file_is_not_sorted_by_id():
    customers, _ = process_single_file(make_transactions(['zoe', 'adam', 'zoe', 'mia']))
    assert profiles(customers) == EXPECTED


def test_customers_keep_first_appearance_order():
    # Row order feeds KMeans, so sorting the IDs instead would alter cluster labels.
    customers, _ = process_single_file(make_transactions(['zoe', 'adam', 'zoe', 'mia']))
    assert customers['customer_id'].tolist() == ['zoe', 'adam', 'mia']


def test_rows_without_a_customer_id_do_not_become_a_customer():
    customers, _ = process_single_file(make_transactions(['zoe', None, 'adam', 'mia']))
    assert profiles(customers) == EXPECTED


def test_blank_ids_do_not_add_a_customer_when_file_has_no_demographics():
    raw = make_transactions(['zoe', None, 'adam', 'mia'])
    raw = raw.drop(columns=['age', 'gender', 'income', 'city'])
    customers, _ = process_single_file(raw)
    assert customers['customer_id'].tolist() == ['zoe', 'adam', 'mia']


# --- Reading uploads -------------------------------------------------------

@pytest.mark.parametrize('encoding', ['utf-8', 'ISO-8859-1'])
def test_uploaded_csv_opens_in_either_encoding(encoding):
    upload = BytesIO('customer,city\nAna,Málaga\n'.encode(encoding))
    assert csp.read_uploaded_csv(upload)['city'].tolist() == ['Málaga']


@pytest.mark.parametrize('encoding', ['utf-8', 'ISO-8859-1'])
@pytest.mark.parametrize('app', ['finalmlpro', 'new', 'new3'])
def test_smaller_apps_read_accented_names_in_either_encoding(app, encoding):
    upload = BytesIO('customer,city\nAna,Málaga\n'.encode(encoding))
    assert importlib.import_module(app).load_data(upload)['city'].tolist() == ['Málaga']


# --- Recognising columns ---------------------------------------------------

def three_orders(**columns):
    return pd.DataFrame({'order_id': [1, 2, 3], 'date': '2024-01-01', 'sales': [10.0, 20.0, 30.0], **columns})


@pytest.mark.parametrize('id_column, name_column', [
    ('Customer ID', 'Customer Name'),
    ('customer_id', 'customer_name'),
])
def test_customers_are_told_apart_by_id_when_the_file_also_has_names(id_column, name_column):
    raw = three_orders(**{name_column: ['John Smith', 'John Smith', 'Ann'], id_column: [1, 2, 3]})
    customers, _ = process_single_file(raw)
    assert customers['customer_id'].tolist() == [1, 2, 3]


def test_file_with_two_amount_columns_can_be_read():
    _, tx = process_single_file(three_orders(customer_id=[1, 2, 3], amount=[1.0, 2.0, 3.0]))
    assert tx['amount'].tolist() == [10.0, 20.0, 30.0]


@pytest.mark.parametrize('price_column', ['price', 'UnitPrice', 'PRICEEACH'])
def test_spend_is_price_times_quantity_when_there_is_no_total(price_column):
    raw = three_orders(customer_id=[1, 2, 3], quantity=[10, 1, 2]).rename(columns={'sales': price_column})
    _, tx = process_single_file(raw)
    assert tx['amount'].tolist() == [100.0, 20.0, 60.0]


def test_price_alone_is_the_amount():
    raw = three_orders(customer_id=[1, 2, 3]).rename(columns={'sales': 'price'})
    _, tx = process_single_file(raw)
    assert tx['amount'].tolist() == [10.0, 20.0, 30.0]


# --- Dates -----------------------------------------------------------------

@pytest.mark.parametrize('dates, expected', [
    (['05/03/2024', '24/02/2024', '01/12/2024'], ['2024-03-05', '2024-02-24', '2024-12-01']),  # day first
    (['05/03/2024', '02/24/2024', '12/01/2024'], ['2024-05-03', '2024-02-24', '2024-12-01']),  # month first
])
def test_dates_are_read_in_the_order_that_fits_the_whole_file(dates, expected):
    _, tx = process_single_file(three_orders(customer_id=[1, 2, 3]).assign(date=dates))
    assert tx['purchased_at'].dt.strftime('%Y-%m-%d').tolist() == expected


# --- Orders with several product lines -------------------------------------

def order_lines():
    """ann: order A (two lines, 40 total) and, 10 days later, order B (60)."""
    return pd.DataFrame({
        'transaction_id': ['A', 'A', 'B'],
        'customer_id': ['ann', 'ann', 'ann'],
        'purchased_at': pd.to_datetime(['2024-01-01', '2024-01-01', '2024-01-11']),
        'amount': [10.0, 30.0, 60.0],
        'category': ['Books', 'Home', 'Books'],
    })


def features(raw):
    customers, tx = process_single_file(raw)
    return csp.add_behavioral_features(csp.compute_rfm(customers, tx), tx)


def test_frequency_counts_orders_not_product_lines():
    assert features(order_lines()).loc[0, 'frequency'] == 2


def test_average_order_value_uses_order_totals():
    assert features(order_lines()).loc[0, 'aov'] == 50.0


def test_days_between_purchases_ignores_lines_of_the_same_order():
    assert features(order_lines()).loc[0, 'avg_days_between'] == 10.0


def test_lines_with_a_blank_order_number_still_count_as_a_purchase():
    raw = order_lines().assign(transaction_id=None)
    row = features(raw).loc[0]
    assert (row['frequency'], row['aov']) == (1, 100.0)


# --- Demographics missing from the file ------------------------------------

def test_missing_demographics_are_left_out_not_invented():
    customers, _ = process_single_file(order_lines())
    assert customers.columns.tolist() == ['customer_id']


def summary(label=0, size=10, frequency=5.0, aov=100.0, **extra):
    return {
        'cluster_label': label, 'size': size, 'avg_recency': 30.0,
        'avg_frequency': frequency, 'avg_monetary': frequency * aov, 'avg_aov': aov,
        'engagement_score': 0.01, 'top_categories': {}, 'persona_name': 'Loyal Regular',
        **extra,
    }


@pytest.mark.parametrize('demographics, expected_line', [
    ({}, None),
    ({'avg_age': 41.0}, 'Age ~ 41'),
    ({'avg_income': 52000.0}, 'Income ~ 52,000'),
    ({'avg_age': 41.0, 'avg_income': 52000.0}, 'Age ~ 41, Income ~ 52,000'),
])
def test_persona_mentions_only_the_demographics_it_has(demographics, expected_line):
    lines = csp.generate_persona_from_summary(summary(**demographics)).splitlines()
    before_behavior = lines[2:[l.startswith('Typical') for l in lines].index(True)]
    assert before_behavior == ([expected_line] if expected_line else [])


# --- Persona names ---------------------------------------------------------

@pytest.mark.parametrize('frequency, aov, expected', [
    (5, 150, 'Premium Enthusiast'),
    (9, 150, 'Premium Enthusiast'),
    (9, 100, 'Loyal Regular'),
    (9, 60, 'Bargain Hunter'),
    (5, 60, 'Value-Seeker'),
    (2, 60, 'Occasional Shopper'),
    (2, 100, 'Occasional Shopper'),
    (5, 100, 'Typical Customer'),
])
def test_persona_name_reflects_buying_behavior(frequency, aov, expected):
    # The large segment pins the customer average at 5 orders of 100 each.
    segment = summary(label=0, size=1, frequency=frequency, aov=aov)
    everyone_else = summary(label=1, size=1000, frequency=5, aov=100)
    csp.assign_persona_names([segment, everyone_else])
    assert segment['persona_name'] == expected


def test_persona_text_uses_the_assigned_name():
    assert csp.generate_persona_from_summary(summary()).startswith('Persona: Loyal Regular (Cluster 0)')


def test_same_file_always_gives_the_same_personas():
    raw = pd.concat([
        order_lines().assign(customer_id=f'c{i}', amount=lambda d, i=i: d['amount'] * (i + 1))
        for i in range(12)
    ], ignore_index=True)

    def personas():
        df = features(raw)
        X, _ = csp.prepare_features_for_clustering(df, ['recency', 'frequency', 'aov', 'monetary'])
        _, labels = csp.run_kmeans(X, n_clusters=3)
        summaries = [csp.summarize_cluster(df, labels, label) for label in sorted(set(labels))]
        csp.assign_persona_names(summaries)
        return [csp.generate_persona_from_summary(s) for s in summaries]

    assert personas() == personas()


# --- Blank details for some customers --------------------------------------

def customers_with(**details):
    """One order per customer; each keyword is a column with one value per customer."""
    n = len(next(iter(details.values())))
    return pd.DataFrame({
        'transaction_id': [f'T{i}' for i in range(n)],
        'customer_id': [f'c{i}' for i in range(n)],
        'purchased_at': '2024-01-01',
        'amount': 10.0,
        'category': 'Books',
        **details,
    })


def summarize_everyone(raw):
    df = features(raw)
    return csp.summarize_cluster(df, np.zeros(len(df), dtype=int), 0)


def test_blank_ages_and_incomes_do_not_pull_averages_down():
    result = summarize_everyone(customers_with(age=[30, None, 50], income=[None, 40000, 60000]))
    assert (result['avg_age'], result['avg_income']) == (40.0, 50000.0)


def test_blank_genders_are_not_counted_as_a_gender():
    result = summarize_everyone(customers_with(gender=['Female', None, 'Female']))
    assert result['gender_ratio'] == {'Female': 1.0}


def test_segment_with_no_known_ages_or_incomes_does_not_report_them():
    raw = customers_with(age=[None, None], income=[None, None]).astype({'age': float, 'income': float})
    result = summarize_everyone(raw)
    assert not {'avg_age', 'avg_income'} & result.keys()


def test_clustering_treats_a_blank_age_as_average():
    df = features(customers_with(age=[20, None, 40]))
    scaled, _ = csp.prepare_features_for_clustering(df, ['age'])
    assert scaled.ravel().tolist() == pytest.approx([-1, 0, 1])


def test_customer_with_no_known_category_has_zero_affinity():
    df = features(customers_with(category=['Books', None]))
    assert df['cat_Books'].tolist() == [1.0, 0.0]


def test_blank_amount_does_not_pull_average_order_value_down():
    df = features(three_orders(customer_id=1).assign(sales=[100.0, None, 50.0]))
    assert df.loc[0, 'aov'] == 75.0


def test_words_in_the_age_column_count_as_blank():
    assert summarize_everyone(customers_with(age=['30', 'unknown', '50']))['avg_age'] == 40.0


def test_age_ranges_are_left_out_because_they_are_not_numbers():
    customers, _ = process_single_file(customers_with(age=['25-34', '35-44']))
    assert 'age' not in customers.columns


def test_top_categories_only_lists_categories_the_segment_bought():
    df = features(customers_with(category=['Books', 'Books', 'Home']))
    assert list(csp.summarize_cluster(df, np.array([0, 0, 1]), 0)['top_categories']) == ['cat_Books']


# --- DBSCAN ----------------------------------------------------------------

def blob(center, n=100, seed=0):
    return np.random.default_rng(seed).normal(center, 1.0, size=(n, 2))


def clusters_at_suggested_eps(X):
    _, labels = csp.run_dbscan(X, eps=csp.suggest_dbscan_eps(X, min_samples=5), min_samples=5)
    sizes = np.bincount(labels[labels >= 0])
    return sizes[sizes >= len(X) * 0.1].size  # ignore specks at the edges


@pytest.mark.parametrize('scale', [0.2, 1, 3])
def test_suggested_eps_finds_separate_groups_at_any_scale(scale):
    assert clusters_at_suggested_eps(np.vstack([blob(0), blob(20, seed=1)]) * scale) == 2


def test_suggested_eps_does_not_split_a_single_group():
    assert clusters_at_suggested_eps(blob(0, n=200)) == 1


@pytest.mark.parametrize('min_samples', [2, 20])
def test_suggested_eps_fits_the_input_box_for_extreme_settings(min_samples):
    assert 0.1 <= csp.suggest_dbscan_eps(np.zeros((6, 2)), min_samples) <= 10.0


def test_quality_scores_ignore_outliers():
    X = np.vstack([blob(0), blob(20, seed=1), [[500, 500]]])
    labels = np.array([0] * 100 + [1] * 100 + [-1])
    assert csp.evaluate_clusters(X, labels)['silhouette'] == pytest.approx(silhouette_score(X[:-1], labels[:-1]))


def test_one_group_plus_outliers_has_no_quality_score():
    X = np.vstack([blob(0), [[500, 500]]])
    assert np.isnan(csp.evaluate_clusters(X, np.array([0] * 100 + [-1]))['silhouette'])


@pytest.mark.parametrize('labels, expected', [
    ([-1, -1, -1], 'No segments found'),
    ([0, 0, -1], 'one group'),
    ([0, 0, -1], 'lower EPS'),
    ([0, 0, 1, 1, -1], '1 of 5 customers'),
    ([0, 0, 1, 1], None),
])
def test_result_is_explained(labels, expected):
    note = csp.explain_clusters(np.array(labels))
    assert note is None if expected is None else expected in note


# --- Running app -----------------------------------------------------------

def widget(widgets, label):
    return next(w for w in widgets if w.label == label)


def test_synthetic_data_stays_loaded_when_a_control_changes():
    app = AppTest.from_file(csp.__file__, default_timeout=60).run()
    widget(app.button, 'Generate synthetic dataset').click().run()
    widget(app.slider, 'Number of Clusters').set_value(5).run()
    assert len(app.text_area) == 5  # one persona per cluster


def test_personas_export_as_json():
    df = features(customers_with(age=[30, 40, 50], gender=['Female', 'Male', 'Female']))
    summaries = [csp.summarize_cluster(df, np.array([0, 1, 1]), label) for label in np.array([0, 1])]
    csp.assign_persona_names(summaries)
    exported = json.loads(csp.personas_to_json(summaries))
    assert {label: s['size'] for label, s in exported.items()} == {'0': 1, '1': 2}


def test_json_download_is_offered_without_an_extra_click():
    app = AppTest.from_file(csp.__file__, default_timeout=60).run()
    widget(app.button, 'Generate synthetic dataset').click().run()
    assert [d.proto.label for d in app.get('download_button')] == ['Download Results JSON']


def test_dbscan_explains_an_empty_result():
    app = AppTest.from_file(csp.__file__, default_timeout=60).run()
    widget(app.button, 'Generate synthetic dataset').click().run()
    widget(app.selectbox, 'Clustering algorithm').select('DBSCAN').run()
    assert len(app.text_area) > 0  # the default setting finds something
    features = widget(app.multiselect, 'Select features for clustering')
    features.set_value(['recency', 'frequency', 'monetary', 'aov', 'engagement_score', 'age', 'income']).run()
    widget(app.number_input, 'EPS (DBSCAN)').set_value(0.1).run()
    assert len(app.text_area) == 0
    assert any('No segments found' in w.value for w in app.warning)


def test_dbscan_cannot_be_set_to_make_every_customer_a_segment():
    app = AppTest.from_file(csp.__file__, default_timeout=60).run()
    widget(app.button, 'Generate synthetic dataset').click().run()
    widget(app.selectbox, 'Clustering algorithm').select('DBSCAN').run()
    assert widget(app.slider, 'Min Samples').min == 2  # at 1, nobody needs a neighbour


RFM = ['recency', 'frequency', 'monetary']


def test_app_clusters_on_recency_frequency_and_monetary_by_default():
    app = AppTest.from_file(csp.__file__, default_timeout=60).run()
    widget(app.button, 'Generate synthetic dataset').click().run()
    assert widget(app.multiselect, 'Select features for clustering').value == RFM


def test_demo_clusters_on_the_same_default_features(tmp_path):
    csp.demo_run_and_save(str(tmp_path))
    result = pd.read_csv(tmp_path / 'clustered_customers.csv')
    X, _ = csp.prepare_features_for_clustering(result, RFM)
    _, expected = csp.run_kmeans(X, n_clusters=4)
    assert adjusted_rand_score(result['cluster'], expected) == pytest.approx(1)


def test_only_usable_features_can_be_picked():
    app = AppTest.from_file(csp.__file__, default_timeout=60).run()
    widget(app.button, 'Generate synthetic dataset').click().run()
    picker = widget(app.multiselect, 'Select features for clustering')
    assert not {'customer_id', 'gender', 'city'} & set(picker.options)
    assert {'recency', 'age', 'income', 'cat_Books'} <= set(picker.options)


def test_picking_a_single_feature_asks_for_another():
    app = AppTest.from_file(csp.__file__, default_timeout=60).run()
    widget(app.button, 'Generate synthetic dataset').click().run()
    widget(app.multiselect, 'Select features for clustering').set_value(['recency']).run()
    assert not app.error
    assert [w.value for w in app.warning] == ['Select at least two features']


def upload(script, df):
    app = AppTest.from_file(script, default_timeout=60).run()
    app.file_uploader[0].upload('sales.csv', df.to_csv(index=False).encode(), 'text/csv')
    return app.run()


def test_unreadable_dates_are_reported():
    app = upload(csp.__file__, pd.concat([
        three_orders(customer_id=[i, i + 1, i + 2]).assign(date=['2024-01-0' + str(i + 1), '2024-02-01', bad])
        for i, bad in ((0, 'soon'), (3, '2024-03-01'), (6, '2024-04-01'))
    ]))
    assert any('1 of 9 rows have no readable date' in w.value for w in app.warning)


def test_2d_app_copes_with_a_customer_whose_refunds_exceed_purchases():
    df = pd.DataFrame({
        'ORDERNUMBER': range(6), 'CUSTOMERNAME': list('abcdef'), 'ORDERDATE': '2024-01-01',
        'SALES': [-50.0, 10.0, 200.0, 30.0, 900.0, 60.0],
    })
    app = upload(importlib.import_module('new3').__file__, df)
    assert not app.exception


def test_changing_min_samples_keeps_the_eps_the_user_chose():
    app = AppTest.from_file(csp.__file__, default_timeout=60).run()
    widget(app.button, 'Generate synthetic dataset').click().run()
    widget(app.selectbox, 'Clustering algorithm').select('DBSCAN').run()
    widget(app.number_input, 'EPS (DBSCAN)').set_value(5.0).run()
    widget(app.slider, 'Min Samples').set_value(20).run()
    assert widget(app.number_input, 'EPS (DBSCAN)').value == 5.0
