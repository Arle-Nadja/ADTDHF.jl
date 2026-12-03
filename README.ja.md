# ADTDHF.jl

[English](README.md) · [日本語](README.ja.md)

ADTDHF.jl は、原子核の静的および時間依存 Hartree–Fock（HF・TDHF）方程式を NVIDIA GPU で解く Julia コードです。Skyrme 型エネルギー密度汎関数（EDF）から各占有軌道に対するハミルトニアンの作用 `hψ` を求めます。離散エネルギーを Enzyme.jl で自動微分する方法と、導関数を手実装した方法を切り替えられます。同じ物理条件で両者を比較することもできます。

## 計算を選ぶ

以下のコマンドはリポジトリのルートで実行します。結果ファイルのパスは、実行時に表示される出力ディレクトリを基準にしています。

| 計算したいこと | `python3 scripts/run.py` に渡す引数 | 既定の入力 | 最初に見る結果 |
|---|---|---|---|
| ¹⁶O 基底状態のエネルギーと収束の比較 | `oxygen-hf --method compare` | [oxygen16.toml](configs/oxygen16.toml)、HF 格子 40³ | `comparison.toml` の `final_energy_ad_minus_manual_MeV` が最終エネルギー差。`ad` と `manual` の各表に最終エネルギー、反復回数、最大 HF 残差が入る。 |
| ¹⁶O + ¹⁶O 衝突の時間発展 | `oxygen-collision --method ad` | [oxygen16.toml](configs/oxygen16.toml)、格子 96³、重心系エネルギー 100 MeV、衝突径数 2 fm、計算時間 400 fm/c | `observables.tsv` にエネルギー、半径、フラグメント間距離の時系列、`collision.toml` に終了状態と密度画像の元データの一覧が入る。 |
| ⁴⁸Ca のアイソベクトル双極共鳴 | `calcium-dipole --method ad` | [calcium48.toml](configs/calcium48.toml)、格子 48³、キックあり・なしを各 2000 fm/c | `strength.tsv` にエネルギーごとの双極強度、`spectrum.toml` の `resonance` 表に窓関数ごとのピークと 10–30 MeV 帯の重心エネルギーが入る。 |

## ¹⁶O で全軌道 AD と手実装を比較する

NVIDIA の CUDA ドライバが動作する Linux の GPU 計算機で、Julia **1.13.2** と Python **3.11 以降**を使用します。計算環境は CUDA.jl **6.2.2** と Enzyme.jl **0.13.211** に固定しています。¹⁶O の HF 比較と 10 fm/c の衝突比較は NVIDIA RTX 5000 Ada Generation で実行済みです。[固定した依存関係](environments/linux/Project.toml) · [Manifest](environments/linux/Manifest.toml)

```sh
julia --startup-file=no --project=environments/linux -e 'using Pkg; Pkg.instantiate()'
python3 scripts/run.py oxygen-hf --method compare
```

ランチャーはプロセスから見える最初の GPU を使います。複数の GPU がある場合は `CUDA_VISIBLE_DEVICES` で選択できます。実行ごとに `runs/` の下に新しいディレクトリが作成されます。出力先の親ディレクトリは `ADTDHF_OUTPUT` で変更できます。HF の反復ごとのエネルギーと残差を並べて見るには `comparison.tsv` を開いてください。各経路の最小化履歴は `A/hf.toml` と `C/hf.toml` にあります。

## 微分の方法を選ぶ

**`--method ad`（A、全軌道 AD）** は、全占有軌道の実部と虚部を入力、離散化した全エネルギーをスカラー出力とし、Enzyme の逆モードで微分します。複素軌道を `ψ = x + iy` とすると、軌道 *k* へのハミルトニアンの作用は `hψₖ = (∂E/∂xₖ + i ∂E/∂yₖ) / (2 w nₖ)` です。*w* は格子セルの体積、*nₖ* は軌道の占有数です。実装は [全軌道 AD バックエンド](src/backend/gpu/WholeOrbitalAD.jl) の `whole_gradient!` と `whole_action!` にあります。

**`--method manual`（C、手実装）** は、同じ作用を明示的に実装した導関数から求めます。実時間発展は両経路とも古典的 4 次 Runge–Kutta 法（RK4）です。**`--method compare`** は A と C を順に実行します。各経路の結果を `A/` と `C/` に、比較結果をその親ディレクトリの `comparison.tsv` と `comparison.toml` に保存します。[比較処理](src/backend/analysis/Comparison.jl)

| 比較する計算 | 共通の初期条件 | 比較する量 |
|---|---|---|
| ¹⁶O の HF | 同一の初期軌道から A と C がそれぞれ独立に最小化する。 | 各経路の最終エネルギーと残差、および同じ反復番号でのエネルギー差の最大値。 |
| ¹⁶O + ¹⁶O | A で収束させた同じ基底状態を使い、同じ位置とブーストで両経路の衝突を開始する。 | `comparison.toml` の `max_absolute_difference`。時間を比べるには各経路の `collision.toml` の `evolution_seconds_including_observations` を見る。後半の密度断面を解釈する際は `boundary.tsv` で境界付近の密度も確認できる。 |
| ⁴⁸Ca の双極応答 | 両経路で同じ基底状態を使う。各経路内でキックあり・なしの時間発展を行い、両者の信号の差を取る。 | `comparison.toml` の `max_dipole_difference_fm` と、窓関数ごとのピークエネルギーおよび強度差。 |

⁴⁸Ca で `[calculation].hf_method = "match"` を指定すると、基底状態の計算に選択した微分法を使います（比較モードでは A）。基底状態には `"ad"`、`"manual"`、`"structured"`（密度の段階で自動微分する B 経路）も指定できます。実時間発展の経路は `method` で選びます。

## 長時間計算の前に GPU メモリを見積もる

予定している計算と同じ計算名・微分法・設定を指定します。GPU 計算機では `auto` を指定すると、その時点の空き容量を一度取得します。手元で仮定した容量を調べるときは GiB 単位の数値を指定でき、このモードは Julia の標準ライブラリだけで動作します。

```sh
julia --startup-file=no --project=environments/linux scripts/estimate_memory.jl oxygen-collision --method compare --capacity-gib auto
julia --startup-file=no scripts/estimate_memory.jl oxygen-collision --method compare --capacity-gib 24
```

順番に実行する段階のうち、必要メモリが最大になる段階で判定します。`fits` は一時領域の見積もりを含めて収まること、`tight` は常駐配列が収まっても一時割り当てで不足しうることを表します。`insufficient` の場合、見積もりコマンドは終了コード 1 を返します。計算本体も開始時の見積もりを `gpu_memory.toml` に記録します。実際に使える容量には FFT プラン、メモリアロケータの管理領域、CUDA.jl 側で個別に設定した割り当て上限が影響します。

Python ランチャーは Julia と BLAS を各 1 スレッドで動かし、経過時間とホストメモリに上限を設けます。単独の経路での制限時間は HF が 30 分、衝突が 8 時間、双極応答が 6 時間です。比較モードではそれぞれ 2 倍になります。[ランチャー](scripts/run.py)

## 物理条件を変更する

`--config` に計算条件一式を含む TOML ファイルを渡します。次の例は終了時刻を 10 fm/c に変更し、短い衝突比較を実行します。パラメーターファイルへの相対パスがそのまま使えるように、新しい入力は元の設定ファイルと同じディレクトリに保存します。

```sh
julia --startup-file=no -e '
    using TOML
    config = TOML.parsefile("configs/oxygen16.toml")
    config["duration_fm_c"] = 10.0
    TOML.print(config)
' > configs/oxygen-short.toml &&
python3 scripts/run.py oxygen-collision --method compare --config configs/oxygen-short.toml
```

- 格子間隔、時間刻み、キック、初期軌道の調和振動子幅、収束条件、衝突条件は計算 TOML で指定します。長さは fm、時間は fm/c、エネルギーは MeV です。コマンドラインの `--method` は `[calculation].method` より優先されます。
- 相互作用とクーロン項のパラメーターファイルは `[calculation].parameters` と `[calculation].coulomb` で選びます。相対パスの基準は計算 TOML の位置です。最上位の `profile` で `reference_minimal` または `force_central` を選択します。[SLy4 パラメーター](configs/sly4.toml) · [クーロン項](configs/coulomb.toml) · [EDF の組み立て](src/frontend/edf/Profile.jl)
- 付属の計算例は初期 HF 軌道を生成します。自作の軌道を使う場合は、`[calculation].initial_orbitals` にリトルエンディアン、列優先の `ComplexF64` ファイルを指定します。配列の形は `(格子点数, 2, 占有軌道数)`、格子の x 添字が最も速く変化し、軌道は中性子、陽子の順です。Julia API では `initial_orbitals` に配列も渡せます。実行時に有効だった設定、パラメーター、初期軌道の SHA-256 が記録されます。再現に必要な自作の軌道と追加 EDF のソースは保管してください。

## Julia で EDF を拡張する

局所エネルギー密度を追加するには、中性子密度、陽子密度、パラメーターを引数に取る GPU 対応関数を渡します。以下はエネルギー密度に `k(ρₙ − ρₚ)²` を加える例です。全軌道 AD はこの項も組み込み項と一緒に微分します。手実装との比較には、中性子密度・陽子密度に関する 2 つの偏導関数も渡します。

上記の環境の準備を済ませ、リポジトリのルートから `julia --startup-file=no --project=environments/linux` を起動します。

```julia
include("src/ADTDHF.jl")
using .ADTDHF

energy(n, p, k) = k * (n - p)^2
partials(n, p, k) = (2k * (n - p), -2k * (n - p))
term = LocalDensityTerm(energy, 10.0; partials=partials)
input = load_calculation("oxygen-hf"; method=:compare)
result_dir = run_simulation(input; local_term=term)
```

AD 単独の計算では `LocalDensityTerm(energy, 10.0)` と `method=:ad` を使えます。CLI の `--local-edf FILE` は指定された Julia ファイルをコードとして読み込むため、信頼できるファイルを指定してください。付属の例は相互作用パラメーターから `C_extra`（MeV fm³）を読みます。自分のパラメーターファイルにこのキーを追加して計算 TOML から指定します。メモリ見積もりにも同じ `--config` と `--local-edf` を渡してください。[CLI に渡す拡張例](examples/local_density.jl)

新しい相互作用を追加する際は、[EDF 拡張用の skill](.agents/skills/adtdhf-extend-edf/SKILL.md) で、このインターフェースが使える範囲、AD と手実装の照合方法、別の密度や空間演算子を必要とする項の実装箇所を確認できます。

## ソースの見取り図

| 変更したい内容 | 最初に読むファイル |
|---|---|
| **フロントエンド** — 入力項目、EDF の定義、Julia API | [入力の読み込み](src/frontend/Inputs.jl) · [EDF の定義](src/frontend/edf/) · [計算の入口](src/frontend/Run.jl) |
| **バックエンド** — 全軌道 AD、手実装の導関数、GPU カーネルの最適化 | [全軌道 AD](src/backend/gpu/WholeOrbitalAD.jl) · [最適化した EDF](src/backend/gpu/OptimizedEDF.jl) · [GPU カーネル](src/backend/gpu/) |
| HF の最小化、時間発展、観測量 | [HF ソルバー](src/backend/static/StaticHF.jl) · [時間積分](src/backend/dynamics/) · [計算別の実装](src/backend/simulations/) · [解析](src/backend/analysis/) |
| CPU 参照実装と回帰テスト | [CPU バックエンド](src/backend/cpu/) · [CPU コード生成](scripts/generate_cpu_backend.py) · [テストの入口](test/runtests.jl) |

新しい密度、勾配、非局所演算子を使う項を加える場合は、対応する密度の構成と演算をバックエンドにも実装します。付属する 3 つの計算は GPU 上で実行します。

## ライセンス

[MIT ライセンス](LICENSE)。
