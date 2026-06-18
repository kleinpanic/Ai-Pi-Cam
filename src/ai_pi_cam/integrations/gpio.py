class GpioTrigger:
    @staticmethod
    def trigger(event_label, settings):
        if not settings.features_gpio_enabled:
            return
        import RPi.GPIO  # noqa: F401  lazy — only reached when flag is True
        raise NotImplementedError(
            "GPIO trigger not yet implemented — set GPIO_TRIGGER_PIN in .env"
        )
