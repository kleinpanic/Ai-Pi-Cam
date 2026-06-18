class Notifier:
    @staticmethod
    def notify(event_label, snapshot_path, settings):
        if not settings.features_notifications_enabled:
            return
        import smtplib  # noqa: F401  lazy — only reached when flag is True
        raise NotImplementedError(
            "SMTP notification not yet implemented — set NOTIFY_SMTP_HOST etc. in .env"
        )
