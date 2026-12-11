// src/models/qwen4exp/serve/qfn_session.hpp - a Flash-Next slot as a session of the shared engine: its windows on the engine's
// verifier over the slot's own state, its cells and running state, its prompt reads and its drafts.
#pragma once
#include "dual_drafter.hpp"

#include "qfn_engine.hpp"
#include <limits>

namespace basalt::models::qwen4exp::serve {

class QfnSession final : public basalt::model::BatchSession {
public:
    static constexpr int kBetweenRows = 8192;   ///< a read's chunk while other slots decode (prefill_window_rows)
    QfnSession(QfnEngine& e, int b) : e_(e), b_(b) {}
    int slot() const { return b_; }

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override;
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override;
    void end_prompt() override;
    void between_requests() override { e_.save_profile_due(); }
    void admissions_follow(bool more) override { e_.keep_own_ = more; }
    int prefill_window_rows() const override;
    int prefill_alone_rows() const override { return 0; }   // alone, a read stays one part (its own chunks)
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }   // between rounds, never beside
    int64_t prefill_between_min_rows() const override { return 2 * kBetweenRows; }
    bool prefill_mixed_images() const override { return !e_.mrope_host.empty(); }
    int prefill_mixed_chunk_rows() const override { return (int) std::max<int64_t>(e_.o.prefill_chunk, 0); }
    basalt::model::Result prepare() override;
    int batch_rows() const override;
    int round_rows(int slots) const override;
    int window_rows_class(int rows) const override;
    bool timed_windows() const override { return false; }
    bool measured_rounds() const override { return false; }   // one group a round (batch_groups): no split from measured times
    bool full_draft_windows() const override { return true; }
    bool batch_sampled_drafts() const override {
        return !e_.dual_on() && !e_.o.think_temperatures.configured() && !e_.o.ja_anti_cn && !e_.o.ja_anti_latin;
    }
    std::pair<int, int> routed_experts() const override;
    basalt::model::Result round_begin(int running) override;
    basalt::model::Result decode_kept(basalt::model::ModelSession* const* sessions, const int* kept, int n) override;
    int max_window() const override;
    int cost_window(const float* chance, int n) const override;
    int own_window(const float* chance, int n) const override;
    bool copy_drafts() const override { return max_window() > 1; }   // a window of one row has nothing to copy
    void request_drafter_begin() override;
    void request_drafter_end() override;
    void draft_keep_pick(int32_t pick, bool drafting) override {
        if (!e_.dual_on()) return;
        dual_pick_ = pick;
        dual_draft_next_ = drafting;
    }
    bool keeps_inactive_draft_history() const override { return e_.dual_on(); }
    basalt::model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    bool semi_lossy_drafts() const override { return e_.df_on && !e_.dual_on(); }
    bool scoped_semi_lossy_drafts() const override { return e_.df_on; }
    void draft_keep_relaxed(int row, int32_t id) override {
        if (e_.dual_on()) e_.solo_out[row] = id;
    }
    int32_t draft_target_argmax(int row) const override {
        const int32_t* top = e_.ver.top_ids();
        return top ? top[row * basalt::core::Verifier::kTopIds] : -1;
    }
    bool draft_control_token(int32_t id) const override { return id >= e_.o.relax_special_from; }
    int stale_draft_rows() const override;
    int confident_draft_rows() const override;
    bool solo_only() const override { return e_.ver.solo_max_t() > basalt::kernels::kVerifySegMaxT; }
    basalt::model::Result draft_stale(int32_t anchor, int64_t pos, int64_t grounded, int32_t* ids, float* conf,
                                     int& n, bool chain) override;
    basalt::model::Result draft_catchup(const basalt::model::PrefillRequest& r) override;
    void draft_catchup_end() override;
    void set_draft_launch_hook(const std::function<void()>* hook) override { e_.solo_hook_ = hook; }
    basalt::model::Result draft_batch(basalt::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                      const int* n, int count) override;
    basalt::model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    basalt::model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    basalt::model::Result copy_logits(int row, float* out) override;
    basalt::model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    basalt::model::Result prepare_answer_bias(const float* base, const float* active) override;
    void select_answer_bias(bool active) override { answer_bias_index_ = active; }
    basalt::model::Result set_logit_bias(const float* bias) override;
    basalt::core::DecodeHostTiming::AdaptStats decode_adapt_stats() const override;
    void set_control_vector(bool on) override { basalt::kernels::cvec_set_enabled(on); }
    bool window_parts(basalt::core::WindowParts& p) const override { return e_.window_parts(p); }
    bool slot_logit_bias() const override { return e_.turns || e_.o.default_bias_table; }

    // the cells and the running state
    basalt::model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    int64_t kv_bytes() const override;
    uint64_t kv_room_wanted(int64_t positions) override;
    uint64_t prompt_room_wanted(int64_t tokens) override;
    void kv_room_take() override;
    int64_t kv_ceiling() override;
    std::string take_vram_line() override;
    size_t running_bytes() const override;
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState& s) override;
    basalt::model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    bool reuses_restored_cells() const override { return true; }
    size_t cells_capture_bytes(int64_t positions, const basalt::core::ConversationKvReuse* reuse) const override;
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override;
    size_t park_cells_bytes(int64_t positions, size_t& full_segments) const override;
    std::vector<size_t> park_prefault_sizes(int64_t positions) const override;
    basalt::model::Result save_park_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                                         basalt::core::ConversationSegmentPool* pool) override;
    basalt::model::Result save_reusing_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                                              basalt::core::ConversationKvReuse& reuse, size_t* reused_bytes) override;
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override;
    bool copies_cells() const override;
    bool can_copy_cells_from(const basalt::model::ModelSession& from, int64_t positions) const override;
    basalt::model::Result copy_cells_from(basalt::model::ModelSession& from, int64_t positions) override;
    bool streams_cells() const override;
    basalt::model::Result cells_source(std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions) override;
    basalt::model::Result restore_cells_read(const std::vector<basalt::core::ConversationKv>& shapes,
                                             basalt::core::ConversationKvRead& kv, int64_t positions) override;
    int64_t disk_row_cells() const override { return basalt::kernels::qsa_real_shapes().idx_block; }
    basalt::model::Result set_history(const int32_t* tokens, int64_t n) override;

    // pictures
    bool reads_patches() const override;
    basalt::model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                       basalt::model::ImageGrid& grid) override;
    basalt::model::Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override;
    void images_done() override;
    basalt::model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid grid) override;

    // the engine's facts
    basalt::model::Result probe_env(basalt::program::ProbeEnv& env) override;
    basalt::model::Result probe_command(const std::string& line) override { return e_.probe_command(line); }
    basalt::model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    basalt::model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;

    /// A new request in the slot: its drafter's length rule and draft share start over.
    void reset();

protected:
    const char* batch_name() const override { return "qwen4exp"; }
    int64_t batch_context() const override;
    basalt::model::BatchShared& batch_shared() override;
    cudaStream_t batch_stream() const override;
    bool batch_reserve(const basalt::model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const basalt::model::BatchView&, basalt::model::GraphLru<basalt::core::CapturedGraph>::Key&, std::string&) override {
        return true;
    }
    bool batch_forward(const basalt::model::BatchView& v, std::string& err) override;
    bool batch_captured() const override { return false; }
    void batch_take(const basalt::model::BatchView& v, int i) override;
    const int32_t* batch_draw(const basalt::model::BatchView& v, int i, std::string& err) override;

private:
    friend class QfnEngine;
    std::unique_ptr<basalt::core::DeviceArena> request_bias_storage_;
    const float* request_bias_rows_[2]{};
    const float** request_bias_table_ = nullptr;
    int answer_bias_index_ = 0;
    const float* bias_row() const {
        return (request_bias_table_ ? request_bias_rows_ : e_.o.default_bias_rows)[answer_bias_index_];
    }
    const float* const* bias_entry() const {
        return (request_bias_table_ ? request_bias_table_ : e_.o.default_bias_table) + answer_bias_index_;
    }
    QfnEngine& e_;
    const int b_;
    // its segment of the last window: first row, rows, position, whether the drafts were its drafter's, the rows kept
    int r0_ = 0, rows_ = 0, kept_ = 0;
    int64_t pos0_ = 0;
    bool own_ = false;
    // the drafter's side: the draft-length rule, the share of drafts accepted and the windows since it last drafted (who
    // takes a draft chain when not every slot can), the drafts it made and their probabilities
    basalt::core::DraftCumAdapt cum_{e_.draft_table()};
    basalt::core::DraftCumAdapt dual_mtp_cum_{basalt::core::DraftCumTable::Mtp};
    DualDrafter dual_;
    DualWindowRule dual_rule_;
    Clock::time_point dual_draft_start_{}, dual_verify_start_{};
    bool track_dual_windows() const { return e_.solo_rule_on_ || e_.dual_window_dump_.is_open(); }
    void dual_proposed(int64_t pos);
    int32_t dual_pick_ = -1;
    bool dual_draft_next_ = false;
    basalt::core::DraftCumAdapt& dual_cum() { return dual_.block() ? cum_ : dual_mtp_cum_; }
    int dual_store() const { return e_.batch_spec ? b_ : e_.mtp.main_store(); }
    bool dual_keep(const float* rows, const int32_t* picks, int keep, int64_t pos, std::string& err);
    void dual_verified(int keep, int rows, bool own, const float* confidence, int64_t pos);
    void stage_dual_context(const basalt::model::DecodeRequest& r);
    void commit_dual_context(const int32_t* ids, int n, int64_t pos, bool react);
    void reset_dual_context();
    std::vector<int32_t> dual_input_;
    int64_t dual_context_pos_ = 0;
    double acc_ = 0.6;
    int64_t since_draft_ = 0;
    int32_t dr_[basalt::spec::DraftPolicy::kMaxT] = {};
    float dp_[basalt::spec::DraftPolicy::kMaxT] = {};
    int n_dr_ = 0;
    int take_i_ = -1;   // the block drafter's drafts of this slot are still in the pass's pinned buffer (draft_end reads them)
    basalt::kernels::SamplerParams last_sp_{};
    int64_t drawn_pos_ = -1;
    int32_t drawn_anchor_ = -1;
    int drawn_idx_ = -1;
    bool catchup_owns_buffers_ = false;
    bool solo_now() const { return e_.solo() || solo_win_; }
    bool solo_win_ = false;   ///< the last window ran on the verifier's solo path
    bool reading_ = false;   ///< a prompt read of this slot is open (its parts after the first, end_prompt)
};

}  // namespace basalt::models::qwen4exp::serve
