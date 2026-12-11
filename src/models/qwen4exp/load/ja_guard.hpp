// CP932-unencodable CJK ideographs in U+3400 through U+9FFF, with the Joyo
// and Jinmeiyo exceptions used by Strata's Japanese guard.
#pragma once

#include <cstdint>
#include <string_view>

#include "basalt/program/json_scan.hpp"

namespace basalt::models::qwen4exp {

inline bool standing_ja_token(std::string_view bytes) {
    constexpr uint64_t rejected[] = {
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0x0000000000000000ULL,
        0x64b9dabdbc0c9074ULL, 0xbff5fffb1c1f17d3ULL, 0xfbb6868824c9a09aULL, 0xe73a9fc51c0f1328ULL,
        0xc8ae7fffcbfc19f4ULL, 0x67967dff81141f37ULL, 0x7f9f17fcd2a952b7ULL, 0x3a973fc5526c99e3ULL,
        0xfdbfc08139a9559fULL, 0xde8aefdfeb9e7c32ULL, 0xbf43cffff8eddfdeULL, 0xf5cf9f57ba9d59dbULL,
        0x637bfbfd7a8bfde8ULL, 0xee1d80cbebea8004ULL, 0x9f00e08add10499aULL, 0x989cc93cc7bfc58fULL,
        0xf036b94fdf4db226ULL, 0x5fc079c797af4367ULL, 0xadcd41b667e9dc77ULL, 0x38d3ff22145bdd54ULL,
        0x70f57be4d91e5e18ULL, 0x76403dbeaa61d814ULL, 0xf7b29c9e7ab7ffebULL, 0xfa3000c1552f80f3ULL,
        0x84bf85be57fc00e5ULL, 0xc714faff7ffdb8baULL, 0x8ef364cbeffa23aeULL, 0x5bfb9c99fefffc68ULL,
        0xbcf53fffffae7f2fULL, 0xa7fffff7cf376f8eULL, 0xffbea07f08fff126ULL, 0x9d7fffe76befff4fULL,
        0xfea97dfff62ffdbfULL, 0xfaefe2eff7feaffbULL, 0xefafbfdaffef7b3eULL, 0x59f2bff6b275bef0ULL,
        0xf67ede3f6eb354e6ULL, 0x7ffff98dfdfc3b7aULL, 0xfff6ebe2fff7f4fbULL, 0xe96ffff66fa3b636ULL,
        0xdbcc7beddddff39aULL, 0xbddaf5f9b869f3fcULL, 0xb0f3b6ff2f77ffd7ULL, 0xc17827cf2c55eb5dULL,
        0xbe79815be09e71fbULL, 0xdee7a852d2443c6fULL, 0xb1fbeec7d5b7dbe1ULL, 0x77bff29fe9e4f5bfULL,
        0xef9f7dde6afdfdf5ULL, 0x7fffebbbfbfffdbcULL, 0x8ffffffff3fbffffULL, 0xf3fffdb5ff3ee5f9ULL,
        0xbfbaebfbffbfe5ffULL, 0xfad4f587420cffd6ULL, 0x7c86bf83405f4456ULL, 0x3a96a40916e2ed02ULL,
        0x00fddeeabbb51009ULL, 0xfdbd2fccbfd4129cULL, 0xa235e4bdffecefffULL, 0xd39e58fcfdffff5fULL,
        0xfffffd7b700db77fULL, 0xffb74dffeff2a7fbULL, 0xc87faffbdffee76bULL, 0x9741b61597b2cdffULL,
        0xde3657dfd1bde7b3ULL, 0x0083ffe17f4faf46ULL, 0xfe1fd73eeb1f7b65ULL, 0x2224ecf053b678f1ULL,
        0xae4d5d1d760441e5ULL, 0x6d74c139cd35aaddULL, 0xcd6798fcbc70e240ULL, 0x56dcf7ee8c3fcfd7ULL,
        0xfbfd701cc59a3fffULL, 0xff5e40c259dad3b1ULL, 0xce83f936732bc1c5ULL, 0xf120fe742ad5ff1fULL,
        0x0f6eee7c73dd1cb4ULL, 0xbf04365358d7826bULL, 0xbbbba56ff8acbb7bULL, 0x0a2bffb7fffec037ULL,
        0x76e23bbd13a088feULL, 0x2dbdbef6b6d7947cULL, 0xc5dde7bfa601f9e2ULL, 0x3f150ffcc460481bULL,
        0x1bff767f7dfdec79ULL, 0xf33bb47fef5e4dffULL, 0xb7cbe05076bb2cf6ULL, 0xfb8fbdf5f3ba7da6ULL,
        0xbbafcebfef375fbfULL, 0xfabf7d7efeffbffbULL, 0xe5fa95cf9bd3fef7ULL, 0x9ba96f30faeb9f59ULL,
        0x340f63e7ceffffdeULL, 0xfe4aefb39c1d1edfULL, 0xcd7e474d657cac73ULL, 0xf3fdcc18f57b6785ULL,
        0x678d1e4e2fc72932ULL, 0xfba63c0b1d7b75e1ULL, 0x2cebb7badc3dbc65ULL, 0x0042fdbec9bffd6dULL,
        0x5a2d823f170f14f6ULL, 0x2f505b802db43dbdULL, 0xf4277db8cb5ee55fULL, 0x37c52d6b9ae43bacULL,
        0xccebf1f9bf37ffe1ULL, 0x3f2fff774de09ea0ULL, 0xe9945e3a57675fd5ULL, 0xf9fb3f747a4b50afULL,
        0x5daefa91e1fb06ccULL, 0x8c4712f889c7fbffULL, 0x37e9bf7ee6cdbbf9ULL, 0x55fbd67b9cf68375ULL,
        0xd89eb1f13563e3dbULL, 0x3ef3f7b97cfff62fULL, 0xf6f7abf2ef7e9feeULL, 0xf3fffaeb33f5fff1ULL,
        0x987bff745fbbfbcfULL, 0x74e779a175e6ad77ULL, 0x634173efbe9fd1a6ULL, 0xfff767ff76a3979eULL,
        0x3e6fffe7f7657effULL, 0x9bf27afa0b5ebff8ULL, 0x00f5b7f9f1b2ceb1ULL, 0xfff47ad1d157e9cdULL,
        0x9693f1df357be7efULL, 0xfc6f29a7e9ffffcdULL, 0xeedb6fffe597ae5fULL, 0xe051a2adbcd9671eULL,
        0xa8ff050451d7f05fULL, 0x3fbb377f66bf9bf7ULL, 0x5b3b7bdb4ebe6ffaULL, 0x3e6b6fff9fc5e5cbULL,
        0x3ef9e7f2ffc57db9ULL, 0xeaee1faf66efffddULL, 0xfdd5fbe5ff7dbea8ULL, 0xbb9527ec76cfffb0ULL,
        0xbffaee3f12dd755dULL, 0xcefe77f7fefdefffULL, 0xf0f707fffdfbb9dfULL, 0xddfdffff5dff76ffULL,
        0xefbfffbde9ef7defULL, 0xdfffad0bed9fad3fULL, 0xbdfdeeff7dcf7aefULL, 0x25df8f1e7f4abcf5ULL,
        0x039acafff7fedfbfULL, 0x9debfd7954fbe63eULL, 0xbdb96f7affbbff78ULL, 0xcc7fcdf8f57abfa3ULL,
        0x3f2f31cf473ffbffULL, 0xf25afaf7ff7f3fcfULL, 0xd7f3fdffffbff56fULL, 0xbedd9bd6bfbb98faULL,
        0x7b83b99bfffffd17ULL, 0xbfb679e221dffffdULL, 0xdffeff7b3ffff5f7ULL, 0xfe38bd32efef7bffULL,
        0xe27066972ad58fc5ULL, 0x7e26510ac1ed41afULL, 0x8cd1f7d7dbed313bULL, 0x2be2fdf3b4cbdb53ULL,
        0xf7eeff687fffd5fdULL, 0x82bae879eebbee3bULL, 0x786ebfbfa1b6b622ULL, 0xb6ebbb45273bdab3ULL,
        0xea7ffd8e37ffe46dULL, 0x3dfff695f3ffff3eULL, 0x45b6cfdebffdb7ffULL, 0xeff71d53e37fdf7fULL,
        0x7bebff1cffcbeffbULL, 0xebeb67efdfffbfdfULL, 0xabdf7977fb558f3dULL, 0xdfef6e7ffbecf39dULL,
        0xabfee3bffdf9bf7dULL, 0x7b7fdeda1b16fc7cULL, 0x19f6bb3fd7ef1bccULL, 0xf7feed257ed9f5fcULL,
        0x0779bffe686f96feULL, 0x59aef5f1ff7e1db2ULL, 0x7bbe39ff7e13fee5ULL, 0x78be531049d15247ULL,
        0xfd97ee9eb4fd72abULL, 0xfbccaf5fdfa8449fULL, 0xfeeddbfd084b573fULL, 0xff37dd8edfff652cULL,
        0x1e7ff3757f61df7eULL, 0xbfd7efce7eae4ff6ULL, 0x9df19649765ad5f1ULL, 0xb2ab7f7a2ebbbbdaULL,
        0x79d227f8e04ed38aULL, 0xdd91beb1a7be2683ULL, 0x124807f261f77dffULL, 0xf7eb6cec8a99737fULL,
        0x9159b7b137fbf1cdULL, 0x45fed93f998bd3b5ULL, 0xffffffffe7a228f3ULL, 0xffffffffffffffffULL,
        0xfabfffffffffffffULL, 0xfc5ab07e7ecc8f5fULL, 0xdcbb3ce59befaa13ULL, 0xe5f6f5bcffcbeb9dULL,
        0x57b7fefdec5ae784ULL, 0x1d227ef93abbfbbfULL, 0xfbe949d9d2b7e50fULL, 0xceed7fcd91bfafa7ULL,
        0xbdf57df7f3fff81bULL, 0x78ecb79f7fc4b7bfULL, 0x1ad6fce6cbd77af2ULL, 0xa3e7da5678f5dcbaULL,
        0xfc17a1ff263a8859ULL, 0xbe3932ab58ffff7eULL, 0xd4f5479f5dfbd7ffULL, 0xf1e5f7152561ffdfULL,
        0xfc8976f7ee3fbd81ULL, 0x6757fffbfefa79deULL, 0xdfddf2fa3bb7b95fULL, 0xd72875fe6eb7ab5dULL,
        0xcedde9fafff78767ULL, 0xf95d05b1f77fbcbfULL, 0x64ebdffd6deef7ebULL, 0x6fefafffe9bcd1adULL,
        0xdfdfcfbd7a45ffbeULL, 0xbf7fd0f7f857b0f4ULL, 0xf9fe20afe56cfa6eULL, 0xb17ff9cfcfde5dfdULL,
        0x7ffe5ffbfb37f33bULL, 0xf5fdf77f2bce9fffULL, 0xffbe71e7ffd7e3ffULL, 0xb4ff0def35ef952fULL,
        0x776ffddfeaf9d8b2ULL, 0x7eafbab67d57a5ffULL, 0xd3f777fb7fffdffbULL, 0xb53b7ffefffaf72eULL,
        0xf5bdff71ff9d1f5fULL, 0x1f5af6f19573cfaaULL, 0x7f4cb7ebbd3bd6f9ULL, 0x8cc3fefd4ccf7fc1ULL,
        0xf6bff3df8ff2eb6bULL, 0x3f6b5bae3fbfcfe5ULL, 0x5bf3693dfa377235ULL, 0xfeefff37cbfbfffeULL,
        0xe325dbd75632aaf2ULL, 0xedf085b2b7c8febdULL, 0x2dface04bad5cd4bULL, 0xba35972823bb476bULL,
        0xbdf7e6bcd12eaf68ULL, 0x5f6867bf62b72dfdULL, 0xfffffffff9b2abf6ULL, 0xffffffffffffffffULL,
        0x7b7fffffffffffffULL, 0xe8ffe3f9fbdeaabdULL, 0x462200789eef89dbULL, 0xc3eedba2a3f59a60ULL,
        0xffffffffffa2524fULL, 0xff24d72fffffffffULL, 0xbbf7fef7fdfffbddULL, 0x6fd772f553bf67fbULL,
        0xffcefbff1ffe78ffULL, 0xefabffe67ddee86bULL, 0xbffc63fdfde5d34dULL, 0x86fff7f377fb429fULL,
        0x34f779bf45c3e9d7ULL, 0xffffffe16f7f8d8bULL, 0x63781e7727ffffffULL, 0xd86e519bfbedbfcbULL,
        0xac99bf7019041794ULL, 0x4a1b1c54ac801159ULL, 0xfedd7ab7fffd7960ULL, 0xdf5fdee9b7ffbbfdULL,
        0xfffadf7ffddbfffbULL, 0xfe53e9d3feab81ffULL, 0xfacf73ebef7ad57bULL, 0x6f9f9f05023c043cULL,
        0x696fedffbfcc9bbfULL, 0xbe7dff2bb17cb4ceULL, 0xfd7fdf7fe295fed6ULL, 0x60f3d96efd527fffULL,
        0xf3db269098fe7fbbULL, 0xafdeaffee72fd6efULL, 0xfdfe8f6ffb2fefffULL, 0xfefffecd9e3cfeb7ULL,
        0xfa9df7fdf8e6ff77ULL, 0x0f5efbfab3f1fecdULL, 0xfffffffffffffffdULL, 0xffffffffffffffffULL,
        0xffffffffffffffffULL, 0xff7fffffffffffffULL, 0xa5fbde42fca17172ULL, 0xffffffd9ee8fcb77ULL,
        0x77fb3afdefffffffULL, 0xda12eb8307fe47eaULL, 0xe4287a76c44f129fULL, 0xf53af2f3e59d850cULL,
        0x94f2fb6fadb51a2eULL, 0xe9edd4a8ad995ca3ULL, 0xffe7d6b6eefe578dULL, 0x77939fffeff7f6b7ULL,
        0xc66ecfedfa706e91ULL, 0xffe4775fb64f07bfULL, 0xffbd7affffffffffULL, 0x8feb15fb67ffffa7ULL,
        0x9fffae6c9ee2e9d7ULL, 0xffffffffff58e5dbULL, 0xefe78edfbc3fffffULL, 0x76f99ffb56d8fe8dULL,
        0xbf7ef6fffdf33fddULL, 0xfffff1cb735f9fd2ULL, 0xeefedeffffffffffULL, 0xf76d13b32ce57feeULL,
        0xe7f938537affffbfULL, 0xffcb7ffffaed1fc1ULL, 0xf5ed92fe7f313ff7ULL, 0xffd8fee1f7a979beULL,
        0xb1fa1fcdf7c2c8aeULL, 0xfebfff7efb7bfe3fULL, 0xffffffffffffffffULL, 0xffa6e55fffffffffULL,
        0x37ffe2b777dbbc37ULL, 0xfbfa67ec8dfcfeadULL, 0xf2eb75effbff7d7fULL, 0xd8fb5fbffd777fa9ULL,
        0xffffffffb1ffffffULL, 0x5cdfffffffffffffULL, 0x20ffd99f5f51e6fdULL, 0xc52f7ede84e80fefULL,
        0xb7ffeffcffd7be7fULL, 0xff3beb307feb33ffULL, 0xfffffffecfdfdfffULL, 0xffffffffffffffffULL,
    };
    // Unicode Script=Hangul or Script=Cyrillic. A split UTF-8 fragment alone identifies neither.
    constexpr uint32_t scripts[][2] = {
        {0x400, 0x484}, {0x487, 0x52f}, {0x1100, 0x11ff}, {0x1c80, 0x1c8a},
        {0x1d2b, 0x1d2b}, {0x1d78, 0x1d78}, {0x2de0, 0x2dff}, {0x302e, 0x302f},
        {0x3131, 0x318e}, {0x3200, 0x321e}, {0x3260, 0x327e}, {0xa640, 0xa69f},
        {0xa960, 0xa97c}, {0xac00, 0xd7a3}, {0xd7b0, 0xd7c6}, {0xd7cb, 0xd7fb},
        {0xfe2e, 0xfe2f}, {0xffa0, 0xffbe}, {0xffc2, 0xffc7}, {0xffca, 0xffcf},
        {0xffd2, 0xffd7}, {0xffda, 0xffdc}, {0x1e030, 0x1e06d}, {0x1e08f, 0x1e08f},
    };
    bool valid = true;
    bool rejected_kanji = false;
    for (size_t i = 0; i < bytes.size();) {
        const size_t first = i;
        const uint8_t ch = static_cast<uint8_t>(bytes[i]);
        const size_t width = ch < 0x80 ? 1 : ch >= 0xc2 && ch < 0xe0 ? 2 :
                             ch >= 0xe0 && ch < 0xf0 ? 3 : ch >= 0xf0 && ch <= 0xf4 ? 4 : 0;
        bool complete = width && bytes.size() - i >= width;
        for (size_t j = 1; complete && j < width; ++j)
            complete = (static_cast<uint8_t>(bytes[i + j]) & 0xc0) == 0x80;
        if (!complete) {
            valid = false;
            ++i;
            continue;
        }
        const uint32_t cp = basalt::program::json::next_cp(bytes, i);
        if ((width == 3 && (cp < 0x800 || (cp >= 0xd800 && cp <= 0xdfff))) ||
            (width == 4 && (cp < 0x10000 || cp > 0x10ffff)) || i != first + width) {
            valid = false;
            continue;
        }
        for (const auto& range : scripts)
            if (cp >= range[0] && cp <= range[1]) return true;
        if (cp >= 0x3400 && cp <= 0x9fff) {
            const uint32_t offset = cp - 0x3400;
            rejected_kanji |= ((rejected[offset / 64] >> (offset % 64)) & 1) != 0;
        }
    }
    return valid && rejected_kanji;
}

}  // namespace basalt::models::qwen4exp
