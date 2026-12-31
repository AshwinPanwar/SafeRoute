# Information Security Policy

These rules protect customer data and company systems. Exceptions are granted only in writing by the security lead.

## SEC-11 Passwords and sign-in

Use the company password manager for every account. Passphrases must have at least 14 characters. Regular forced changes are not required, but change a password at once if it may have been exposed. A second factor is mandatory, and text messages do not count as one.

## SEC-12 Laptops and phones

Company devices use full-disk encryption and lock after five minutes without activity. Personal phones may read mail only through the managed app. Do not connect USB sticks from unknown sources.

## SEC-21 Lost or stolen equipment

Call the security hotline on extension 7911 within one hour of noticing that a device is missing, even at night. The team will wipe it remotely. Then file a police report and forward the reference number. Nobody is blamed for reporting quickly.

## SEC-24 Data classification

Information is public, internal, confidential or restricted. Customer addresses are confidential. Payment data and identity documents are restricted and may never be sent by email or pasted into chat tools.

## SEC-27 Access reviews

System owners check who has access every quarter and remove anything that is no longer needed. Access ends on the last working day of a leaver, before 18:00. Shared accounts are forbidden.

## SEC-31 Production access

Engineers have no standing access to production. Request a temporary grant through the break-glass tool. It lasts four hours, records every command and notifies the security channel.

## SEC-33 Encryption standards

Data at rest is encrypted with AES-256. Connections must use TLS 1.3, or TLS 1.2 where a partner cannot support the newer version. Keys live in the vault and rotate every 90 days.

## SEC-38 Suspicious messages

Do not click links or open attachments in an unexpected message. Use the Report button in the mail client, which sends the original to the security team. Real colleagues never ask for gift cards, one-time codes or urgent bank transfers.

## SEC-42 Third-party suppliers

A supplier that handles confidential data must complete the security questionnaire and sign a data processing agreement before receiving any records. Reviews are repeated once a year.

## SEC-45 Retention and deletion

Order records are kept for seven years for tax reasons. Support conversations are erased after 24 months and application logs after 30 days. Customers who ask for erasure must receive an answer within one month.

## SEC-51 Vulnerability handling

Critical flaws in internet-facing systems are patched within 48 hours and high-severity ones within 14 days. CVE-2025-31177 in the image library was accepted as a risk until the v2.4.0 release, because the affected function is not used.
