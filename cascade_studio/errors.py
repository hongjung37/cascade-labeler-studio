"""사용자에게 그대로 보여 줄 수 있는 메시지를 담는 예외."""


class StudioError(Exception):
    """복구 방법을 설명할 수 있는 예상된 오류."""


class ParseError(StudioError):
    """모델 응답을 라벨로 해석할 수 없음."""


class BudgetExceeded(StudioError):
    """예상 비용이 설정한 상한을 넘음."""


class SafetyError(StudioError):
    """파일 작업 안전 조건을 만족하지 못함."""
