# JRA共通データ取得経路 v1 — 架空データ準備の運用

本PRは人間がレビューする制度実装である。初期状態は無効。現versionにJV-Link接続、データベース作成、任意コマンドの実行機能はない。採択済み設計と今回の全クラス化を踏まえ、個別案件の許可はGitHubの承認証拠と共通台帳で確認する。[設計PR #59](https://github.com/kazuponbaseball-cell/keiba_ai_project/pull/59)

## 対象と拡張の単位

対象母集団はJRA全クラス。開催・レースを指定して出馬表を取り込み、競走条件をそのまま保持する。新馬 `701` は照会条件の一つで、入力判定には使わない。初回実取得の検証単位はあくまで1レース、開催前21暦日。以下は後続の個別案件で実装するデータの境界である。

| 初版の対象 | 識別と保存粒度 |
|---|---|
| 出馬表（RA/SEの出馬表版） | RAに公式レースキーと競走条件、SEにレースキー×10桁の血統登録番号。対象クラスによってキー、検査、保存方法を変えない。 |
| 厩舎・騎手 | 出馬表時点のSE項番20・30の5桁コードを文字列で保持する。乗替り・転厩は版と時点を区別し、欠損を他の馬や現在の所属から埋めない。調教の騎乗者は推測しない。 |
| 坂路・ウッド（HC/WC） | 種別×トレセン×実施日・時分×血統登録番号。馬から一対多で照会し、当時入手済み／遡及観測と、確認済み0件／未取得を区別する。 |

参照するキーは公式レコードに対応する。[JV-Data仕様書](https://jra-van.jp/dlb/sdv/sdk/JV-Data4901.pdf)

共通利用の単位は「レース」「レースの出走馬」「馬・日時の観測」「提供・受信・訂正の版」である。新馬戦分析は条件コードで、厩舎別調教分析は出馬表の厩舎コードで同じ記録を照会する。独自馬柱も同じ出走馬キーを使う。将来の過去成績・通過順位・馬体重・斤量は出走馬、レースラップはレース・区間、血統は馬、馬場情報は場・日時、オッズはレース・組合せ・取得時点に結ぶ。33ラップ分析・展開分析は、必要な記録が別途承認された後の利用先とする。初版でこれらのテーブル、アダプター、分析ロジックは作らない。

新ソースや新列は、異なるversionの厳密なschema・profileを人間が審査してから追加する。v1の許可列を広げる実行時設定は提供しない。オッズを含む市場情報の取込・戦略接続の権限は初版にない。将来取得できても既存の候補freeze前の利用禁止、strategyの75点基準、BUY停止は引き続き適用する。

## 有効化と停止

1. 制度PRを人間レビュー・mergeする。この時点の `synthetic_prepare_enabled` はfalse。
2. 人間が、実データ・JVキャッシュ・鍵をマウントしないオフラインのfixture環境と、旧writerを含む全経路のgrant消費管理を確認する。別の人間管理のgovernance PRで [有効化記録](../../research/DATA_ACQUISITION_V1_ACTIVATION.json) の `synthetic_prepare_enabled` だけをtrueにしてmainへmergeする。環境の隔離はこの台帳CLIが提供する機能ではない。隔離を確認できない場合は有効化しない。
3. このversionはGitHub current mainの `research/REGISTRY.jsonl` が正本の期間に限る。G2移行前に取得経路を無効化して旧writerを停止する。公式G2 policyが移行または利用可能を示す場合、旧経路は処理を拒否する。別台帳への切替機能はない。
4. 有効化を取り消すときはmain側の値をfalseに戻す。新たな準備作業の開始前には毎回下記の読取り専用確認を行う。過去の出力を許可証として再使用しない。実データ許可をtrueに書き換えても受理されない。Windows側の通信・保存・資源の強制を検証し、別versionとして人間レビューするまで実取得は無効。

## 将来の個別案件で使用する手順

以下は手順の書式で、今回のPRでは案件・Issue・grantを生成しない。 `<id>` は新しい `DAQ-YYYYMMDD-NNN`、`<base>` は有効化記録を含むmainのcommit。ファイルはUTF-8、BOMなし、LFで保存する。

1. 新しいIssue番号を取得し、6項目の受け入れ条件・架空の期待値・境界／失敗例を `research/drafts/<id>.fixture-plan.md` に記す。本文には実レコードを入れない。ファイル実体のSHA-256を取得する。
2. 下記のproposal生成コマンドの標準出力を `research/scopes/<id>.proposal.json` に保存する。[schema](../../research/schemas/race_data_acquisition_proposal_v1.schema.json) の固定profile、許可列、変更可能な2ファイル、1レース、実データ禁止を変更したscopeは分類されない。schemaおよび計画のハッシュも案件digestに入る。表示用のキューは不要。
3. `proposed` は共通台帳にpending eventを1件作る。scope・計画・eventを人間がmergeした後で、承認者が凍結Issueに `APPROVED_TO_PREPARE <proposal_scope_digest>` をコメントする。digestはproposedの出力から取得する。
4. 最新mainに更新した作業場所でprepare grantを登録し、人間mergeする。再度更新して `preparing` を登録・人間mergeする。各操作はGitHubのallowlist・base祖先・current main・台帳・元コメントを必要な段階で再確認する。どのローカルeventもそれ自体では準備を許可しない。
5. 次の読取り専用確認が成功した時点で、検証した案件・計画と指定された隔離環境に限って架空入力の実装・試験へ進める。確認はコマンドを起動せず、台帳にも追記しない。将来の実取得の申請や承認はこの経路では受け付けない。`invalid` は終端で、同じIDを再開できない。

```text
python scripts/research/race_data_acquisition_contract.py <id> --base-commit <base> --issue-number <issue> --fixture-plan-sha256 <sha256>
python scripts/research/update_registry.py <id> proposed
python scripts/research/update_registry.py <id> approved_to_prepare --issue-number <issue> --approval-comment-id <comment_id>
python scripts/research/update_registry.py <id> preparing
python scripts/research/update_registry.py <id> preparing --check-preparation
```

承認コメントは1回だけ消費する。取得・strategy・Infrastructureのどの経路で消費したIDも再grantには使用できない。準備の再検証は消費済みの同一証拠を照合する。未mergeの台帳、編集・削除されたコメント、Issue違い、scope・計画・schemaの変更、無効化、実データやRUNNINGの要求は拒否する。
