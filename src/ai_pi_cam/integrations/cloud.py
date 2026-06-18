class CloudUploader:
    @staticmethod
    def upload(snapshot_path, settings):
        if not settings.features_cloud_enabled:
            return
        import requests  # noqa: F401  lazy — only reached when flag is True
        raise NotImplementedError(
            "Cloud upload not yet implemented — set CLOUD_UPLOAD_TOKEN etc. in .env"
        )
