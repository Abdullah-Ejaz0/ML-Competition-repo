"""Multi-Channel Messaging & Alerting Kit (In-App + Email SMTP + Slack/Discord Webhook + SMS/WhatsApp).

Gracefully falls back to 'SIMULATED_LOCAL' when credentials/internet are not configured,
so your live judge demo NEVER crashes if venue Wi-Fi drops!
"""
from __future__ import annotations

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Dict, List, Optional

import requests

from kits.database import AppDatabase


class MessagingKit:
    """Dispatch real-time alerts when ML predictions trigger business thresholds."""

    def __init__(self, db: Optional[AppDatabase] = None):
        self.db = db or AppDatabase()

    def send_email(self, recipient: str, subject: str, body_text: str, body_html: Optional[str] = None) -> str:
        host = os.getenv("SMTP_HOST", "")
        port = int(os.getenv("SMTP_PORT", "587"))
        user = os.getenv("SMTP_USER", "")
        password = os.getenv("SMTP_PASSWORD", "")

        if not (host and user and password):
            return "SIMULATED_LOCAL (Set SMTP_HOST/SMTP_USER/SMTP_PASSWORD in .env for live email)"

        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = user
            msg["To"] = recipient
            msg.attach(MIMEText(body_text, "plain"))
            if body_html:
                msg.attach(MIMEText(body_html, "html"))

            with smtplib.SMTP(host, port, timeout=8) as server:
                server.starttls()
                server.login(user, password)
                server.sendmail(user, [recipient], msg.as_string())
            return "SENT_LIVE"
        except Exception as exc:
            return f"FALLBACK_LOCAL ({exc})"

    def send_webhook(self, webhook_url: str, title: str, message: str, color_hex: str = "EF4444") -> str:
        url = webhook_url or os.getenv("ALERT_WEBHOOK_URL", "")
        if not url:
            return "SIMULATED_LOCAL (Set ALERT_WEBHOOK_URL in .env for live Discord/Slack)"

        try:
            # Works for both Discord (embeds/content) and Slack (text)
            if "discord" in url.lower():
                payload: Dict[str, Any] = {
                    "embeds": [{
                        "title": title,
                        "description": message,
                        "color": int(color_hex, 16),
                    }]
                }
            else:
                payload = {"text": f"*{title}*\n{message}"}

            resp = requests.post(url, json=payload, timeout=6)
            return "SENT_LIVE" if 200 <= resp.status_code < 300 else f"HTTP_{resp.status_code}"
        except Exception as exc:
            return f"FALLBACK_LOCAL ({exc})"

    def send_whatsapp_or_sms(self, phone: str, message: str) -> str:
        sid = os.getenv("TWILIO_ACCOUNT_SID", "")
        token = os.getenv("TWILIO_AUTH_TOKEN", "")
        from_num = os.getenv("TWILIO_FROM_NUMBER", "")

        if not (sid and token and from_num):
            return "SIMULATED_LOCAL (Set TWILIO_ACCOUNT_SID/TOKEN/FROM_NUMBER in .env for live SMS/WhatsApp)"

        try:
            url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
            resp = requests.post(
                url,
                data={"From": from_num, "To": phone, "Body": message},
                auth=(sid, token),
                timeout=8,
            )
            return "SENT_LIVE" if 200 <= resp.status_code < 300 else f"HTTP_{resp.status_code}"
        except Exception as exc:
            return f"FALLBACK_LOCAL ({exc})"

    def dispatch(
        self,
        channel: str,
        recipient: str,
        subject: str,
        message: str,
        prediction_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        ch = channel.lower().strip()
        if ch == "email":
            html = f"<h3>{subject}</h3><p>{message.replace(chr(10), '<br>')}</p>"
            status = self.send_email(recipient, subject, message, html)
        elif ch in ("webhook", "slack", "discord"):
            status = self.send_webhook(recipient, subject, message)
        elif ch in ("sms", "whatsapp"):
            status = self.send_whatsapp_or_sms(recipient, f"{subject}: {message}")
        else:
            status = "DELIVERED_IN_APP"

        notif_id = self.db.log_notification(
            prediction_id=prediction_id,
            channel=channel.upper(),
            recipient=recipient or "In-App Alert Center",
            subject=subject,
            message=message,
            delivery_status=status,
        )
        return {
            "id": notif_id,
            "channel": channel.upper(),
            "recipient": recipient or "In-App Alert Center",
            "subject": subject,
            "message": message,
            "delivery_status": status,
        }

    def auto_alert_if_high_risk(
        self,
        prediction_id: int,
        risk_tier: str,
        label: str,
        score: Optional[float],
        recommended_action: str,
        channels: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Automatically fire alerts whenever a prediction is classified as HIGH risk."""
        if risk_tier != "HIGH":
            return []
        target_channels = channels or ["in_app"]
        score_str = f"{score:.3f}" if score is not None else "N/A"
        subject = f"[HIGH PRIORITY] Case #{prediction_id}: {label}"
        body = (
            f"Automated ML Alert for Case #{prediction_id}\n"
            f"Prediction: {label} (Score: {score_str})\n"
            f"Recommended Action: {recommended_action}"
        )
        sent = []
        for ch in target_channels:
            recipient = os.getenv("DEFAULT_ALERT_RECIPIENT", "ops-team@company.local")
            if ch in ("webhook", "slack", "discord"):
                recipient = os.getenv("ALERT_WEBHOOK_URL", "")
            sent.append(self.dispatch(ch, recipient, subject, body, prediction_id=prediction_id))
        return sent
