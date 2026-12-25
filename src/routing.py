"""Rule-based department routing. This is NOT a machine learning prediction.

The model predicts an intent; this fixed table then picks the department.
The departments are invented for this project.
"""

DEPARTMENT_INTENTS = {
    "Card Services": [
        "activate_my_card", "apple_pay_or_google_pay", "card_about_to_expire",
        "card_acceptance", "card_arrival", "card_delivery_estimate", "card_linking",
        "card_not_working", "change_pin", "contactless_not_working",
        "disposable_card_limits", "get_disposable_virtual_card", "get_physical_card",
        "getting_spare_card", "getting_virtual_card", "order_physical_card",
        "pin_blocked", "virtual_card_not_working", "visa_or_mastercard",
    ],
    "Fraud and Security": [
        "card_payment_not_recognised", "cash_withdrawal_not_recognised",
        "compromised_card", "direct_debit_payment_not_recognised",
        "lost_or_stolen_card", "lost_or_stolen_phone",
    ],
    "Payments and Disputes": [
        "Refund_not_showing_up", "card_payment_fee_charged", "declined_card_payment",
        "extra_charge_on_statement", "pending_card_payment", "request_refund",
        "reverted_card_payment?", "transaction_charged_twice",
    ],
    "Cash and ATM": [
        "atm_support", "card_swallowed", "cash_withdrawal_charge",
        "declined_cash_withdrawal", "pending_cash_withdrawal",
        "wrong_amount_of_cash_received",
    ],
    "Transfers": [
        "balance_not_updated_after_bank_transfer", "beneficiary_not_allowed",
        "cancel_transfer", "declined_transfer", "failed_transfer", "pending_transfer",
        "receiving_money", "transfer_fee_charged", "transfer_into_account",
        "transfer_not_received_by_recipient", "transfer_timing",
    ],
    "Top-ups": [
        "automatic_top_up", "balance_not_updated_after_cheque_or_cash_deposit",
        "pending_top_up", "supported_cards_and_currencies",
        "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
        "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits",
        "top_up_reverted", "topping_up_by_card", "verify_top_up",
    ],
    "Currency Exchange": [
        "card_payment_wrong_exchange_rate", "exchange_charge", "exchange_rate",
        "exchange_via_app", "fiat_currency_support",
        "wrong_exchange_rate_for_cash_withdrawal",
    ],
    "Account and Identity": [
        "age_limit", "country_support", "edit_personal_details", "passcode_forgotten",
        "terminate_account", "unable_to_verify_identity", "verify_my_identity",
        "verify_source_of_funds", "why_verify_identity",
    ],
}

INTENT_TO_DEPARTMENT = {
    intent: department
    for department, intents in DEPARTMENT_INTENTS.items()
    for intent in intents
}


def route(intent):
    return INTENT_TO_DEPARTMENT[intent]
