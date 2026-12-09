import sys
p='/opt/src/Strata-kvgrow/src/program/generate.cpp'
s=open(p).read()
reps=[]
def rep(old,new,tag):
    global s
    n=s.count(old)
    print(tag,'count',n)
    if n!=1:
        print('FAIL_COUNT',tag); sys.exit(2)
    s=s.replace(old,new,1)

# H4: batch MTP slot drafter joins its slot's elastic group
old='''                if (!d->load(o.mtp, draft_geometry, slot_s, o.spec, err, o.mtp_window, &mtp)) {
                    std::fprintf(stderr, "strata generate: batch MTP slot %d: %s%s\\n", b, err.c_str(),
                                 vram_free_note().c_str());
                    return 1;
                }'''
new='''                if (strata::core::qsa_kv_elastic()) {
                    const char* si = std::getenv("STRATA_KV_GROW_SLOT_INIT");
                    strata::core::qsa_set_kv_elastic_group(b + 1, si != nullptr && std::atoll(si) > 0 ? std::atoll(si) : 4096);
                }
                const bool loaded = d->load(o.mtp, draft_geometry, slot_s, o.spec, err, o.mtp_window, &mtp);
                strata::core::qsa_set_kv_elastic_group(0);
                if (!loaded) {
                    std::fprintf(stderr, "strata generate: batch MTP slot %d: %s%s\\n", b, err.c_str(),
                                 vram_free_note().c_str());
                    return 1;
                }'''
rep(old,new,'H4')

# H8: grow calls pass the group, state and log per group
rep('bool ok = strata::core::qsa_kv_elastic_grow(target, grow_take);',
    'bool ok = strata::core::qsa_kv_elastic_grow(target, grow_take, grp);','H8a')
rep('ok = strata::core::qsa_kv_elastic_grow(target, grow_take);',
    'ok = strata::core::qsa_kv_elastic_grow(target, grow_take, grp);','H8b')
rep('''        kvg.fresh += fresh;
        kvg.cells = strata::core::qsa_kv_elastic_cells();''',
    '''        kvg.fresh += fresh;
        kvg_cells(grp) = strata::core::qsa_kv_elastic_cells(grp);''','H8c')
old='''        std::fprintf(stderr, "strata: K/V grown to %lld cells (%.2f GiB); the expert cache gave %lld slots for it, "
                             "%lld hotter experts moved to colder ones' slots (%lld of %lld slots hold experts)%s\\n",
                     (long long) kvg.cells, (double) strata::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                     (long long) gave, (long long) moved, (long long) (kvg.lo + (xcache.slots() - kvg.top)),
                     (long long) xcache.slots(),
                     fresh > 0 ? " - and new VRAM, the cache being at its floor" : "");'''
new='''        char who[32] = "";
        if (grp > 0) std::snprintf(who, sizeof who, " of batch slot %d", grp - 1);
        std::fprintf(stderr, "strata: K/V%s grown to %lld cells (%.2f GiB, all %.2f GiB); the expert cache gave %lld "
                             "slots for it, %lld hotter experts moved to colder ones' slots (%lld of %lld slots hold "
                             "experts)%s\\n",
                     who, (long long) kvg_cells(grp), (double) strata::core::qsa_kv_elastic_mapped_bytes(grp) / 1073741824.0,
                     (double) strata::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                     (long long) gave, (long long) moved, (long long) (kvg.lo + (xcache.slots() - kvg.top)),
                     (long long) xcache.slots(),
                     fresh > 0 ? " - and new VRAM, the cache being at its floor" : "");'''
rep(old,new,'H8d')

# H10: trim log per group + kvg_room helper
old='''        std::fprintf(stderr, "strata: K/V trimmed to %lld cells; %lld slots back to the expert cache, refilled from "
                             "the profile\\n", (long long) kvg.cells, (long long) (kvg.lo - lo0));'''
new='''        char who[32] = "";
        if (grp > 0) std::snprintf(who, sizeof who, " of batch slot %d", grp - 1);
        std::fprintf(stderr, "strata: K/V%s trimmed to %lld cells; %lld slots back to the expert cache, refilled from "
                             "the profile\\n", who, (long long) kvg_cells(grp), (long long) (kvg.lo - lo0));'''
rep(old,new,'H10a')
rep('''    // ---- the resident RAM mode (--resident-experts / --resident-cpu-experts): the experts the GPU cache does not''',
'''    // Whether group `grp` can hold `cells` cells now, without growing (a window in the middle of a
    // prompt read must not shrink the expert cache under it)
    auto kvg_room = [&](int grp, int64_t cells) -> bool {
        if (!strata::core::qsa_kv_elastic()) return true;
        if (!kvg.on) return strata::core::qsa_kv_elastic_cells(grp) >= cells;
        return kvg_cells(grp) >= cells;
    };
    // ---- the resident RAM mode (--resident-experts / --resident-cpu-experts): the experts the GPU cache does not''','H10b')

# H12: BYIELD grows the slot's K/V before copying the part read
old='''                    if (can) park_slot(ys);   // the conversation the slot holds, before this read overwrites it
                    if (can && copy_to_slot(ys, pre, ye)) {'''
new='''                    if (can) park_slot(ys);   // the conversation the slot holds, before this read overwrites it
                    // --kv-grow: the slot's K/V holds the part read (grown at this chunk boundary)
                    const bool room = !can || kvg_groups <= 1 ||
                                      (kvg_ensure(q + 256, [&] { cudaDeviceSynchronize(); apply_pending(true); }, ys + 1) &&
                                       kvg_room(ys + 1, q + 256));
                    if (!room) ye = "its K/V cannot grow";
                    if (can && room && copy_to_slot(ys, pre, ye)) {'''
rep(old,new,'H12')

# H13: batch admission grows/trims the slot's K/V before the copy
old='''                const auto tc0 = Clock::now();
                if (cont) park_slot(admit_slot);   // the conversation the slot holds, before this one overwrites it
                if (cont && !copy_to_slot(admit_slot, live, err)) {'''
new='''                const auto tc0 = Clock::now();
                if (cont) park_slot(admit_slot);   // the conversation the slot holds, before this one overwrites it
                // --kv-grow: the slot's own K/V (and its drafter's) holds this conversation; what it held beyond goes
                // back to the expert cache
                if (cont && kvg_groups > 1) {
                    const int64_t need = (int64_t) live.size() + 256;
                    if (!kvg_trim(need, 0, admit_slot + 1) ||
                        !kvg_ensure(need, [&] { cudaDeviceSynchronize(); apply_pending(true); }, admit_slot + 1) ||
                        !kvg_room(admit_slot + 1, need)) {
                        std::fprintf(stderr, "strata serve: batch admission: slot %d's K/V cannot hold %lld tokens\\n",
                                     admit_slot, (long long) need);
                        bs[(size_t) admit_slot].cached = false;
                        cont = false;
                    }
                }
                if (cont && !copy_to_slot(admit_slot, live, err)) {'''
rep(old,new,'H13')

open(p,'w').write(s)
print('WROTE',p)
