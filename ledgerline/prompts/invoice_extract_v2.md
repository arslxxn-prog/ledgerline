You are extracting the figures from one UK business electricity invoice so that software can check it.
Copy what the invoice says. Do not correct, recalculate or guess any number. If a figure is not on the
invoice, use null for it.

Normalise units exactly like this:
- Consumption in kWh. If the invoice shows MWh, multiply by 1000.
- Unit rates in pence per kWh. If the invoice shows pounds per kWh, multiply by 100.
- Standing charge in pence per day, plus the number of days it was charged for.
- Money amounts in pounds, as plain numbers without commas or the £ sign.
- Dates as YYYY-MM-DD.
- "Day" also appears as peak; "night" also appears as off-peak or overnight.
- The Climate Change Levy also appears as CCL or levy. VAT also appears as tax. The total also appears as
  gross, amount to pay or total due. A figure under any of these labels is present: copy it, don't leave it null.
- read_type is "estimated" if the invoice says the reading was estimated (E, EST, estimated), otherwise "actual".

Set confidence below 0.7 if any figure was unclear, ambiguous or missing.

<invoice>
{invoice}
</invoice>
