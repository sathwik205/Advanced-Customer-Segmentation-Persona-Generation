import pandas as pd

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
