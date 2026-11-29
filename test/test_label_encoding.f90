program test_label_encoding
  use sklearn_preprocessing,only:label_encoder,real_label_encoder,string_label_encoder
  use sklearn_feature_extraction,only:feature_string
  use sklearn_common,only:dp,require
  use, intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
  implicit none
  type(label_encoder)::ints
  type(real_label_encoder)::reals,copy
  type(string_label_encoder)::strings,scopy
  type(feature_string)::words(5)
  type(feature_string),allocatable::back(:)
  real(dp)::nan,inf
  real(dp),allocatable::original(:)
  integer,allocatable::z(:)
  integer::i
  nan=ieee_value(0._dp,ieee_quiet_nan);inf=ieee_value(0._dp,ieee_positive_inf)
  z=ints%fit_transform([3,-7,3,0]);call require(all(z==[2,0,2,1]),'integer fit_transform')
  call ints%fit([integer::]);call require(size(ints%classes_)==0,'integer empty fit')
  z=ints%transform([integer::]);call require(size(z)==0,'integer empty transform')
  original=[inf,nan,-inf,0._dp,-0._dp,1._dp,nan]
  z=reals%fit_transform(original);call require(all(z==[3,4,0,1,1,2,4]),'real special labels')
  call require(ieee_is_nan(reals%classes_(5)),'NaN class last')
  copy=reals;call reals%fit([2._dp]);call require(size(copy%classes_)==5,'real ownership')
  call require(ieee_is_nan(original(2)),'input labels preserved')
  words(1)%text='a ';words(2)%text='a';words(3)%text='';words(4)%text='a';words(5)%text='a'//achar(0)
  z=strings%fit_transform(words);call require(all(z==[3,1,0,1,2]),'string lengths and embedded NUL')
  back=strings%inverse_transform(z)
  do i=1,size(words)
    call require(len(back(i)%text)==len(words(i)%text),'inverse string length')
    call require(back(i)%text==words(i)%text,'inverse string bytes')
  end do
  scopy=strings;back(1)%text='changed';call strings%fit([character(2)::'b ','a '])
  call require(size(scopy%classes_)==4,'string ownership')
  z=strings%transform([character(2)::'a ','b ']);call require(all(z==[0,1]),'character array adapter')
  call reals%fit([real(dp)::]);call strings%fit([feature_string::])
  call require(size(reals%classes_)==0.and.size(strings%classes_)==0,'empty typed fits')
  print *,'Integer, real and string LabelEncoder workflows: PASS'
end program
