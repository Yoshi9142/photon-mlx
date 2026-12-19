class HarmonyDecoder:
    def __init__(self, tok):
        self.tok = tok
        self.channel = ""
        self.section = None
        self.ids = []
        self.emitted = ""

        self.controls = {
            tok.convert_tokens_to_ids(f"<|{name}|>"): name
            for name in (
                "start", "channel", "message",
                "end", "return", "call", "constrain"
            )
        }

    def feed(self, token):
        control = self.controls.get(token)

        if control is not None:
            if control == "channel":
                self.channel = ""
                self.section = "channel"
            elif control == "message":
                self.section = "content"
            else:
                self.section = None
                self.channel = ""

            self.ids = []
            self.emitted = ""
            return {}

        self.ids.append(token)

        text = self.tok.decode(
            self.ids, skip_special_tokens=True
        )

        if self.section == "channel":
            self.channel = text.strip()
            return {}

        if self.section != "content":
            return {}

        key = {
            "analysis": "reasoning_content",
            "final": "content"
        }.get(self.channel)

        if key is None or text.endswith("\ufffd"):
            return {}

        if not text.startswith(self.emitted):
            return {}

        delta = text[len(self.emitted):]
        self.emitted = text

        return {key: delta} if delta else {}
