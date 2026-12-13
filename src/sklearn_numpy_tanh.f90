! NumPy 2.2.6 loops_hyperbolic.dispatch.c.src SIMD f64 tanh (BSD).
! The table/polynomial derives from NumPy/SVML; retained NumPy BSD notices:
! LICENSES/numpy-COPYING and LICENSES/numpy-SVML-LICENSE.
! Scalar Fortran adapter preserves the FMA evaluation for kernel arithmetic.
module sklearn_numpy_tanh
  use sklearn_common,only:dp
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_fma,ieee_is_nan,ieee_is_finite,ieee_value,ieee_quiet_nan
  implicit none
  private
  public::numpy_tanh
  integer(int64),parameter::table_bits(18,0:15)=reshape([ &
    int(z'0',int64), int(z'0',int64), int(z'3ff0000000000000',int64), &
    int(z'bbf0b3ea3fdfaa19',int64), int(z'bfd5555555555555',int64), int(z'bce6863ee44ed636',int64), &
    int(z'3fc1111111112ab5',int64), int(z'bda1ea19ddddb3b4',int64), int(z'bfaba1ba1990520b',int64), &
    int(z'be351ca7f096011f',int64), int(z'3f9664f94e6ac14e',int64), int(z'bea8c4c1fd7852fe',int64), &
    int(z'bf822404577aa9dd',int64), int(z'befdd99a221ed573',int64), int(z'3f6e3be689423841',int64), &
    int(z'bf2a1306713a4f3a',int64), int(z'bf55d7e76dc56871',int64), int(z'3f35e67ab76a26e7',int64), &
    int(z'3fcc000000000000',int64), int(z'3fcb8fd0416a7c92',int64), int(z'3fee842ca3f08532',int64), &
    int(z'bfca48aaeb53bc21',int64), int(z'bfd183afc292ba11',int64), int(z'3fc04dcd0476c75e',int64), &
    int(z'3fb5c19efdfc08ad',int64), int(z'bfb0b8df995ce4df',int64), int(z'bf96e37bba52f6fc',int64), &
    int(z'3f9eaaf3320c3851',int64), int(z'bf94d3343bae39dd',int64), int(z'bfccce16b1046f13',int64), &
    int(z'403d8b07f7a82aa3',int64), int(z'4070593a3735bab4',int64), int(z'c0d263511f5baac1',int64), &
    int(z'c1045e509116b066',int64), int(z'41528c38809c90c7',int64), int(z'41848ee0627d8206',int64), &
    int(z'3fd4000000000000',int64), int(z'3fd35f98a0ea650e',int64), int(z'3fed11574af58f1b',int64), &
    int(z'bfd19921f4329916',int64), int(z'bfcc1a4b039c9bfa',int64), int(z'3fc43d3449a80f08',int64), &
    int(z'3fa74c98dc34fbac',int64), int(z'bfb2955cf41e8164',int64), int(z'3ecff7df18455399',int64), &
    int(z'3f9cf823fe761fc1',int64), int(z'bf7bc748e60df843',int64), int(z'bf81a16f224bb7b6',int64), &
    int(z'bf9f44ab92fbab0a',int64), int(z'bfccab654e44835e',int64), int(z'40169f73b15ebe5c',int64), &
    int(z'4041fab9250984ce',int64), int(z'c076d57fb5190b02',int64), int(z'c0a216d618b489ec',int64), &
    int(z'3fdc000000000000',int64), int(z'3fda5729ee488037',int64), int(z'3fea945b9c24e4f9',int64), &
    int(z'bfd5e0f09bef8011',int64), int(z'bfc16e1e6d8d0be6',int64), int(z'3fc5c26f3699b7e7',int64), &
    int(z'bf790d6a8eff0a77',int64), int(z'bfaf9d05c309f7c6',int64), int(z'3f97362834d33a4e',int64), &
    int(z'3f9022271754ff1f',int64), int(z'bf8c89372b43ba85',int64), int(z'bf62cbf00406bc09',int64), &
    int(z'3fb2eac604473d6a',int64), int(z'3fd13ed80037dbac',int64), int(z'c025c1dd41cd6cb5',int64), &
    int(z'c0458d090ec3de95',int64), int(z'4085f09f888f8ada',int64), int(z'40a5b89107c8af4f',int64), &
    int(z'3fe4000000000000',int64), int(z'3fe1bf47eabb8f95',int64), int(z'3fe6284c3374f815',int64), &
    int(z'bfd893b59c35c882',int64), int(z'bf92426c751e48a2',int64), int(z'3fc1a686f6ab2533',int64), &
    int(z'bfac3c021789a786',int64), int(z'bf987d27ccff4291',int64), int(z'3f9e7f8380184b45',int64), &
    int(z'bf731fe77c9c60af',int64), int(z'bf8129a092de747a',int64), int(z'3f75b29bb02cf69b',int64), &
    int(z'3f45f87d903aaac8',int64), int(z'bf6045b9076cc487',int64), int(z'bf58fd89fe05e0d1',int64), &
    int(z'bf74949d60113d63',int64), int(z'3fa246332a2fcba5',int64), int(z'3fb69d8374520eda',int64), &
    int(z'3fec000000000000',int64), int(z'3fe686650b8c2015',int64), int(z'3fe02500a09f8d6e',int64), &
    int(z'bfd6ba7cb7576538',int64), int(z'3fb4f152b2bad124',int64), int(z'3faf203c316ce730',int64), &
    int(z'bfae2196b7326859',int64), int(z'3f8b2ca62572b098',int64), int(z'3f869543e7c420d4',int64), &
    int(z'bf84a6046865ec7d',int64), int(z'3f60c85b4d538746',int64), int(z'3f607df0f9f90c17',int64), &
    int(z'bf5e104671036300',int64), int(z'3f2085ee7e8ac170',int64), int(z'3f73f7af01d5af7a',int64), &
    int(z'3f7c9fd6200d0ade',int64), int(z'bfb29d851a896fcd',int64), int(z'bfbded519f981716',int64), &
    int(z'3ff4000000000000',int64), int(z'3feb2523bb6b2dee',int64), int(z'3fd1f25131e3a8c0',int64), &
    int(z'bfce7291743d7555',int64), int(z'3fbbba40cbef72be',int64), int(z'bf89c7a02788557c',int64), &
    int(z'bf93a7a011ff8c2a',int64), int(z'3f8f1cf6c7f5b00a',int64), int(z'bf7326bd4914222a',int64), &
    int(z'bf4ca3f1f2b9192b',int64), int(z'3f5be9392199ec18',int64), int(z'bf4b852a6e0758d5',int64), &
    int(z'3f19bc98ddf0f340',int64), int(z'3f23524622610430',int64), int(z'bf1e40bdead17e6b',int64), &
    int(z'3f02cd40e0ad0a9f',int64), int(z'3ed9065ae369b212',int64), int(z'bef02d288b5b3371',int64), &
    int(z'3ffc000000000000',int64), int(z'3fee1fbf97e33527',int64), int(z'3fbd22ca1c24a139',int64), &
    int(z'bfbb6d85a01efb80',int64), int(z'3fb01ba038be6a3d',int64), int(z'bf98157e26e0d541',int64), &
    int(z'3f6e4709c7e8430e',int64), int(z'3f60379811e43dd5',int64), int(z'bf5fc15b0a9d98fa',int64), &
    int(z'3f4c77dee0afd227',int64), int(z'bf2a0c68a4489f10',int64), int(z'bf0078c63d1b8445',int64), &
    int(z'3f0d4304bc9246e8',int64), int(z'beff12a6626911b4',int64), int(z'3ee224cd6c4513e5',int64), &
    int(z'be858ab8e019f311',int64), int(z'beb8e1ba4c98a030',int64), int(z'3eb290981209c1a6',int64), &
    int(z'4004000000000000',int64), int(z'3fef9258260a71c2',int64), int(z'3f9b3afe1fba5c76',int64), &
    int(z'bf9addae58c7141a',int64), int(z'3f916df44871efc8',int64), int(z'bf807b55c1c7d278',int64), &
    int(z'3f67682afa611151',int64), int(z'bf4793826f78537e',int64), int(z'3f14cffcfa69fbb6',int64), &
    int(z'3f04055bce68597a',int64), int(z'bf00462601dc2faa',int64), int(z'3eec12eadd55be7a',int64), &
    int(z'bed13c415f7b9d41',int64), int(z'3eab9008bca408af',int64), int(z'be24b645e68eeaa3',int64), &
    int(z'be792fa6323b7cf8',int64), int(z'3e6ffd0766ad4016',int64), int(z'be567e924bf5ff6e',int64), &
    int(z'400c000000000000',int64), int(z'3feff112c63a9077',int64), int(z'3f6dd37d19b22b21',int64), &
    int(z'bf6dc59376c7aa19',int64), int(z'3f63c6869dfc8870',int64), int(z'bf53a18d5843190f',int64), &
    int(z'3f3ef2ee77717cbf',int64), int(z'bf2405695e36240f',int64), int(z'3f057e48e5b79d10',int64), &
    int(z'bee2bf0cb4a71647',int64), int(z'3eb7b6a219dea9f4',int64), int(z'be6fa600f593181b',int64), &
    int(z'be722b8d9720cdb0',int64), int(z'3e634df71865f620',int64), int(z'be4abfebfb72bc83',int64), &
    int(z'3e2df04d67876402',int64), int(z'be0c63c29f505f5b',int64), int(z'3de3f7f7de6b0eb6',int64), &
    int(z'4014000000000000',int64), int(z'3fefff419668df11',int64), int(z'3f27ccec13a9ef96',int64), &
    int(z'bf27cc5e74677410',int64), int(z'3f1fb9aef915d828',int64), int(z'bf0fb6bbc89b1a5b',int64), &
    int(z'3ef95a4482f180b7',int64), int(z'bee0e08de39ce756',int64), int(z'3ec33b66d7d77264',int64), &
    int(z'bea31eaafe73efd5',int64), int(z'3e80cbcc8d4c5c8a',int64), int(z'be5a3c935dce3f7d',int64), &
    int(z'3e322666d739bec0',int64), int(z'be05bb1bcf83ca73',int64), int(z'3dd51c38f8695ed3',int64), &
    int(z'bd95c72be95e4d2c',int64), int(z'bd7fab216b9e0e49',int64), int(z'3d69ed18bae3ebbc',int64), &
    int(z'401c000000000000',int64), int(z'3feffffc832750f2',int64), int(z'3ecbe6c3f33250ae',int64), &
    int(z'becbe6c0e8b4cc87',int64), int(z'3ec299d1e27c6e11',int64), int(z'beb299c9c684a963',int64), &
    int(z'3e9dc2c27da3b603',int64), int(z'be83d709ba5f714e',int64), int(z'3e66ac4e578b9b10',int64), &
    int(z'be46abb02c4368ed',int64), int(z'3e2425bb231a5e29',int64), int(z'be001c6d95e3ae96',int64), &
    int(z'3dd76a553d7e7918',int64), int(z'bdaf2ac143fb6762',int64), int(z'3d8313ac38c6832b',int64), &
    int(z'bd55a89c30203106',int64), int(z'3d2826b62056aa27',int64), int(z'bcf7534c4f3dfa71',int64), &
    int(z'4024000000000000',int64), int(z'3feffffffdc96f35',int64), int(z'3e41b4865394f75f',int64), &
    int(z'be41b486526b0565',int64), int(z'3e379b5ddcca334c',int64), int(z'be279b5dd4fb3d01',int64), &
    int(z'3e12e2afd9f7433e',int64), int(z'bdf92e3fc5ee63e0',int64), int(z'3ddcc74b8d3d5c42',int64), &
    int(z'bdbcc749ca8079dd',int64), int(z'3d9992a4beac8662',int64), int(z'bd74755a00ea1fd3',int64), &
    int(z'3d4de0fa59416a39',int64), int(z'bd23eae52a3dbf57',int64), int(z'3cf7787935626685',int64), &
    int(z'bccad6b3bb9eff65',int64), int(z'3ca313e31762f523',int64), int(z'bc730b73f1eaff20',int64), &
    int(z'402c000000000000',int64), int(z'3fefffffffffcf58',int64), int(z'3d8853f01bda5f28',int64), &
    int(z'bd8853f01bef63a4',int64), int(z'3d8037f57bc62c9a',int64), int(z'bd7037f57ae72aa6',int64), &
    int(z'3d59f320348679ba',int64), int(z'bd414cc030f2110e',int64), int(z'3d23c589137f92b4',int64), &
    int(z'bd03c5883836b9d2',int64), int(z'3ce191ba5ed3fb67',int64), int(z'bcbc1c6c063bb7ac',int64), &
    int(z'3c948716cf3681b4',int64), int(z'bc6b5e3e9ca0955e',int64), int(z'3c401ffc49c6bc29',int64), &
    int(z'bc12705ccd3dd884',int64), int(z'3bea37aa21895319',int64), int(z'bbba2cff8135d462',int64), &
    int(z'4034000000000000',int64), int(z'3ff0000000000000',int64), int(z'3c73953c0197ef58',int64), &
    int(z'bc73955be519be31',int64), int(z'3c6a2d4b50a2cff7',int64), int(z'bc5a2ca2bba78e86',int64), &
    int(z'3c44b61d9bbcc940',int64), int(z'bc2ba022e8d82a87',int64), int(z'3c107f8e2c8707a1',int64), &
    int(z'bbf07a5416264aec',int64), int(z'3bc892450bad44c4',int64), int(z'bba3be9a4460fe00',int64), &
    int(z'3b873f9f2d2fda99',int64), int(z'bb5eca68e2c1ba2e',int64), int(z'babf0b21acfa52ab',int64), &
    int(z'ba8e0a4c47ae75f5',int64), int(z'3ae5c7f1fd871496',int64), int(z'bab5a71b5f7d9035',int64), &
    int(z'0',int64), int(z'3ff0000000000000',int64), int(z'0',int64), &
    int(z'0',int64), int(z'0',int64), int(z'0',int64), &
    int(z'0',int64), int(z'0',int64), int(z'0',int64), &
    int(z'0',int64), int(z'0',int64), int(z'0',int64), &
    int(z'0',int64), int(z'0',int64), int(z'0',int64), &
    int(z'0',int64), int(z'0',int64), int(z'0',int64)],[18,16])
contains
  elemental function numpy_tanh(x)result(value)
    real(dp),intent(in)::x
    real(dp)::value,coef(18),y
    integer(int64)::bits,offset
    integer::index,j
    if(ieee_is_nan(x))then
      value=ieee_value(0._dp,ieee_quiet_nan);return
    end if
    if(.not.ieee_is_finite(x))then
      value=sign(1._dp,x);return
    end if
    bits=iand(transfer(x,0_int64),int(z'7ff8000000000000',int64))
    offset=max(0_int64,min(int(z'78000000000000',int64),bits-int(z'3fc0000000000000',int64)))
    index=int(ishft(offset,-51));coef=transfer(table_bits(:,index),coef)
    y=abs(x)-coef(1);value=coef(18)
    do j=17,2,-1
      value=ieee_fma(value,y,coef(j))
    end do
    value=sign(value,x)
  end function
end module
