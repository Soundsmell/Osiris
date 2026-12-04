# Osiris (`jk.osiris`)

**Osiris v0.1.0**는 Geometry Dash(Windows 64-bit)의 싱글코어 가시성·렌더 스레드 병목, OpenGL VBO 동기화 스톨, 그리고(옵트인 `Ultra` 모드 시) 트리거 그룹 오버헤드를 동시에 제거하는 **이중 티어(Dual-Tier) 하이브리드 FPS & 1% Low 가속 모드**입니다.

* **Tier 1 (기본값 `Max FPS` / `Balanced (1% Low)`) — 데몬리스트 준수**: 물리·충돌·트리거 그룹·플레이어 입력 로직에 개입하지 않으며(`TriggerGroupHook` 비활성화), 바닐라 100% 픽셀 동치 가시성 캐싱(`Fast Visibility Cache`)과 무-스톨 `VAO-0` VBO 스트리밍·배치 가속만으로 평균 프레임과 1% Low를 극대화합니다.
* **Tier 2 (`Ultra (Unchained)` 프리셋) — 옵트인 언체인드 가속**: 비-데몬리스트 환경에서 `GJBaseGameLayer::moveObjects` / `rotateObjects` 트리거 그룹 가속을 추가로 해금하고, 선택형 시각 가지치기 옵션(`Skip Zero-Opacity Object Updates`, `Prune Decoration Glow` — 기본 OFF)을 제공합니다.

모든 설정은 **Attempt-Latched**(레벨 진입 또는 0% 재시작 시에만 반영)이며, 인게임 HUD·디버그 뷰어·단축키를 포함하지 않습니다.

---

## 핵심 가속 엔진 (v0.1.0)

1. **Vanilla-Exact Fast Visibility Cache (`src/hooks/VisibilityHook.*`)**: `PlayLayer::updateVisibility` / `GJEffectManager::calculateLightBGColor`에서 내부 가시 영역의 일반 `GameObject`들을 사전 분할해 `m_keyColors` / `m_keyOpacities` 캐시와 중복 색상·글로우·불투명도 갱신 생략을 수행합니다. (`Ultra` 전용 옵션 켜짐 시 0-알파 업데이트 생략 및 전체 화면 데코 글로우 가지치기 지원)
2. **Zero-Stall `VAO-0` Batch Streaming & Static Level Pre-Allocation (`src/gpu/AtlasStreamOptimizer.*`, `src/gpu/GpuQuadCuller.*`, `src/hooks/DrawNodeHook.*`, `src/hooks/ParticleHook.*`)**:
   - 레벨 진입 시 전체 오브젝트를 1회 정적 스캔해 16-섹션 슬라이딩 윈도우 최대 밀도에 맞춰 배치를 사전 할당합니다(최대 16,384쿼드 `GLushort` 상한).
   - Compatibility Profile `VAO 0` 경로를 유지해 VAO 전환 스톨 없이 깨끗한 배치는 0-업로드로 직결하고, 변경된 배치는 `<= 160`쿼드 오프셋-0 인라인 푸시버퍼 또는 동일 용량 VBO 오퍼닝(`glBufferData(nullptr)` + 오프셋-0 `glBufferSubData`)으로 드라이버 동기화 스톨을 차단합니다.
   - `CCDrawNode::draw` 및 `CCParticleSystemQuad::postStep`에서 활성 정점/파티클이 `0`이면 드라이버 호출을 생략하고 활성 범위만 스트리밍합니다.
3. **2-Way MRU Pure-GPR Batch Traversal & 64-Bit Batch Sort (`src/hooks/BatchDrawHook.*`, `src/hooks/BatchTransformMath.hpp`)**:
   - PE 임포트 성크 언래핑과 1024-슬롯 테이블 + 2-way MRU(및 전용 리프 자식 MRU)로 정적 스프라이트·리프 자식의 가상 호출을 순수 GPR로 생략합니다.
   - 더티 스프라이트는 zero-STLF SSE2 쿼드 조합 + 256-슬롯 0-ULP `TrigLutCache`로 인라인 처리하며, `CCSpriteBatchNode::sortAllChildren`은 64비트 `(zOrder, orderOfArrival)` 키와 O(N) 정렬 사전 스캔·SSE2 인라인 스왑으로 가속합니다.
4. **Opt-In GPU Compute Quad Culler (`src/gpu/GpuQuadCuller.*`, 기본 OFF)**: 극단적으로 많은 쿼드로 GPU 필레이트 병목이 발생할 때 `Custom` 모드에서 OpenGL 4.3/4.4 컴퓨트 셰이더 + 4-슬라이스 비차단 `GLsync` 링으로 절두체/투명 쿼드를 컴팩션해 `glMultiDrawElementsIndirect`로 제출할 수 있습니다.
5. **Ultra Trigger Group Engine (`src/hooks/TriggerGroupHook.*` — `Ultra` 전용)**: `moveObjects`와 `rotateObjects`에서 O(1) 사전 회전 행렬 계산 및 인라인 100유닛 섹션 경계 필터링(`computeSectionIndexExact`)으로 섹션을 넘지 않은 오브젝트의 가상 `updateObjectSection` 호출과 `Decoration` 회전 오버헤드를 제거합니다.

---

## 빌드된 패키지 (`dist/`)

| 파일 경로 | 대상 GD 버전 | 대상 Geode SDK |
| :--- | :--- | :--- |
| `dist/jk.osiris-gd2.2081.geode` | **GD 2.2081** | Geode `v5.11.2` |
| `dist/jk.osiris-gd2.2091.geode` | **GD 2.2091** | Geode `v6.0.0-alpha.1+` |

---

## 설정 항목 (`SettingV3`, Attempt-Latched)

* **Enable Osiris**: 모드 전체 마스터 스위치
* **Optimization Mode**:
  * `Max FPS` (기본값, **Tier 1**): `Fast Visibility Cache` + `VAO-0` VBO 스트리밍 + MRU/SSE2 배치·정렬 가속 (트리거/물리 훅 없음)
  * `Ultra (Unchained)` (**Tier 2, 비-데몬리스트**): Tier 1 전체 + `Ultra Trigger Engine` 및 선택형 `Ultra Mode Pruning` 토글 활성화
  * `Balanced (1% Low)`: Batch/DrawNode/Particle VBO 선할당·스트리밍만 활성화
  * `Custom`: 아래 개별 모듈 스위치를 직접 조합 (`GPU Compute Quad Culler` 포함)
* **Ultra Mode Pruning (Opt-In, Non-Demonlist)**:
  * `Skip Zero-Opacity Object Updates` (기본 `false`)
  * `Prune Decoration Glow` (기본 `false`)
* **Pre-Allocation Budget (MiB)**: 아틀라스·`CCDrawNode`·GPU 컬링 버퍼가 공유하는 최대 여유 메모리 상한 (`64 ~ 1024 MiB`, 기본 `256 MiB`)
