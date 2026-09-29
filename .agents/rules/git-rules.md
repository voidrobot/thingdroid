---
trigger: always_on
---

# Git 커밋 및 푸시 규칙

- **실행 조건**: Git 커밋(`git commit`) 및 푸시(`git push`)는 사용자의 명시적인 요청이 있을 때만 수행한다. (에이전트 임의 실행 금지)
- **외부 참조 코드 관리**: `repos/` 내부의 외부 프로젝트는 Git Submodule(`.gitmodules`)로 관리한다. 상위 저장소에는 서브모듈 커밋 포인터만 기록하며, 서브모듈 내부의 개별 파일이나 변경사항을 상위 저장소 트리에 직접 커밋하지 않는다.
- **언어**: 커밋 메시지는 영문으로 작성한다.
- **형식**: Conventional Commits 규격을 따른다 (예: `feat:`, `fix:`, `chore:`, `docs:`).
- **문체**: 명령형 현재 시제(Imperative mood)를 사용한다 (예: `Add feature`, `Update docs`).
- **기계적 원스톱 실행 (`git add .`)**: 사용자의 커밋/푸시 요청 시 개별 파일명을 일일이 나열하거나 불필요한 사전 상태 확인(`git status`)으로 지연을 초래하지 않고, 기계적으로 `git add . && git commit -m '...' && git push`를 원스톱으로 즉시 직진 처리한다.
- **비대화형 페이저 및 자격 증명 교착 방지 (Non-Interactive Execution)**:
  - 페이저 블로킹 방지: `git diff`, `git log` 등 조회 명령 시 `less` 대기로 인한 행(Hang)을 방지하기 위해 반드시 `git --no-pager`를 사용하거나 `PAGER=cat` 환경에서 실행한다.
  - 프롬프트 대기 방지: `git push`, `git fetch` 등 네트워크 명령 실행 시 자격 증명 입력 대기 교착을 방지하기 위해 `GIT_TERMINAL_PROMPT=0`을 기본 적용한다.
- **동기 대기 보장 (Wait Timeout Optimization)**:
  - 네트워크를 수반하는 Git 작업(`git push`, `git fetch`) 실행 시, 섣부른 백그라운드 태스크 전환으로 인한 지연 체감을 방지하기 위해 동기 대기 시간(`WaitMsBeforeAsync`)을 최소 10,000ms(10초)로 넉넉하게 설정하여 한 턴 안에서 결과를 즉시 확인하고 완료를 보고한다.

