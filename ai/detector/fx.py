"""Approximate rates to GBP, the unit SAML-D amounts are expressed in.

Fixed demo rates: precise enough to put 10,000 JPY and 10,000 EUR on the right
scale. A real deployment must read dated rates from a market data source.
"""
TO_GBP = {"GBP": 1.0, "EUR": 0.86, "USD": 0.78, "JPY": 0.0052, "TND": 0.25,
          "CHF": 0.89, "AED": 0.21, "TRY": 0.022, "MAD": 0.079, "INR": 0.0092,
          "PKR": 0.0028, "NGN": 0.0005, "MXN": 0.043, "ALL": 0.0087}


def to_gbp(amount: float, currency: str) -> float:
    try:
        return amount * TO_GBP[currency.upper()]
    except KeyError:
        raise ValueError(f"no exchange rate for {currency!r}") from None
