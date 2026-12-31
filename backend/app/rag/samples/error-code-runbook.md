# Order Platform Error Runbook

Every error raised by the order platform has a code. Look it up here before paging anybody. Codes beginning with 40 come from shipping, 41 from checkout, 42 from payments and 43 from inventory.

## ERR-4012 Carrier rejected the label

The carrier refused to create a shipping label, almost always because the postcode does not match the city. Open the order, correct the address and press Reissue label. If more than 20 orders fail within an hour, the carrier's validation service is probably down, so switch to the backup carrier.

## ERR-4021 Pickup window missed

No driver collected the parcels before the cut-off. Rebook the pickup in the carrier portal for the next morning. Affected customers receive a delay email automatically. Do not create new labels, because the old ones stay valid for seven days.

## ERR-4027 Parcel exceeds weight limit

The packed weight is above the 30 kg allowed by the carrier. Split the order into two shipments. When the scale reading looks wrong, recalibrate it with the 10 kg reference block.

## ERR-4102 Cart total mismatch

The total calculated by the browser differs from the server's total. A promotion usually ended while the customer was shopping. Ask the customer to refresh the cart. A burst of these errors after a deploy points to a stale price cache: run `pricectl flush`.

## ERR-4112 Discount code already used

A single-use code was entered twice. Check the redemption history. If the first order was cancelled, support can issue a replacement code worth the same amount.

## ERR-4120 Checkout session expired

The shopper left the checkout page idle for more than 30 minutes. Stock reserved for the cart has been released. No action is needed unless the rate rises above two percent, which suggests that the session store is evicting keys early.

## ERR-4201 Card declined

The bank refused the charge. The platform never learns the exact reason. Suggest another payment method and do not retry the same card more than twice, since repeated attempts look like fraud to the bank.

## ERR-4210 Payment captured twice

The customer was charged two times for one order. Refund the later transaction from the payments console the same day and add the tag `double-capture`. Then tell the payments team, because the idempotency key was probably missing.

## ERR-4212 Refund stuck in pending

The payment processor accepted the refund but has not confirmed it after 72 hours. Resubmit it with the original reference. A second refund with a new reference would pay the customer twice.

## ERR-4221 Webhook signature invalid

A message from the payment processor could not be authenticated. Rotated secrets are the usual cause. Compare the active secret in the vault with the one in the processor's dashboard. Never disable signature checks to clear the queue.

## ERR-4301 Negative stock level

More units were sold than exist. Freeze the product, count the shelf and enter the real figure. Orders that cannot be filled should be offered a substitute or a refund within one working day.

## ERR-4310 Warehouse sync delayed

Stock figures from the warehouse are more than 15 minutes old. Check the consumer lag on the `stock-events` topic. Restart the sync worker if the lag keeps growing for five minutes.

## ERR-4312 Unknown part number

An imported order line refers to an item that is not in the catalogue. Often a supplier has dropped the suffix, for example PB-200 in place of PB-200-XL. Correct the line and replay the import.
