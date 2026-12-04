! sklearn 1.6.1 cluster histograms, entropy and pair scores (BSD).
! Typed adapters and CSR result binding are original MIT integration.
module sklearn_cluster_information
 use sklearn_common,only:dp,require
 use sklearn_cluster_information_integer,only:integer_normalized=>normalized_mutual_info_score, &
  integer_adjusted=>adjusted_mutual_info_score,expected_mutual_information, &
  integer_hcv=>homogeneity_completeness_v_measure,integer_entropy=>entropy, &
  integer_pairs=>pair_confusion_matrix,integer_fowlkes=>fowlkes_mallows_score, &
  integer_contingency=>contingency_matrix,label_summary,summarize
 use sklearn_cluster_metrics_core,only:encode_labels,integer_codes
 use sklearn_feature_extraction,only:feature_string
 use sklearn_sparse,only:csr_matrix
 use sklearn_expected_sparse,only:expected_csr
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::normalized_mutual_info_score,adjusted_mutual_info_score,expected_mutual_information
 public::homogeneity_completeness_v_measure,entropy,contingency_matrix,contingency_matrix_csr
 public::pair_confusion_matrix,fowlkes_mallows_score
 interface contingency_matrix
  module procedure contingency_counts,contingency_smoothed
 end interface
 interface expected_mutual_information
  module procedure expected_csr
 end interface
contains
 real(dp)function normalized_mutual_info_score(labels_true,labels_pred,average_method)result(value)
  class(*),intent(in)::labels_true(..),labels_pred(..)
  character(*),intent(in),optional::average_method
  integer,allocatable::a(:),b(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call paired_codes(labels_true,labels_pred,a,b,.true.)
  value=integer_normalized(a,b,average_method)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 real(dp)function adjusted_mutual_info_score(labels_true,labels_pred,average_method)result(value)
  class(*),intent(in)::labels_true(..),labels_pred(..)
  character(*),intent(in),optional::average_method
  integer,allocatable::a(:),b(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call paired_codes(labels_true,labels_pred,a,b,.true.)
  value=integer_adjusted(a,b,average_method)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 subroutine homogeneity_completeness_v_measure(labels_true,labels_pred,homogeneity,completeness,v_measure,beta)
  class(*),intent(in)::labels_true(..),labels_pred(..)
  real(dp),intent(out)::homogeneity,completeness,v_measure
  real(dp),intent(in),optional::beta
  integer,allocatable::a(:),b(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call paired_codes(labels_true,labels_pred,a,b,.true.)
  call integer_hcv(a,b,homogeneity,completeness,v_measure,beta)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end subroutine
 elemental integer(int64)function real_key(x)result(key)
  real(dp),intent(in)::x
  if(ieee_is_nan(x))then
   key=huge(1_int64)
  else if(x==0)then
   key=0
  else
   key=transfer(x,key)
   if(btest(key,63))key=ieor(not(key),not(huge(1_int64)))
  end if
 end function
 function complex_codes(x)result(codes)
  complex(dp),intent(in)::x(:)
  integer,allocatable::codes(:)
  integer(int64),allocatable::a(:),b(:)
  integer,allocatable::order(:),work(:)
  integer::i,n,width,start,middle,last,left,right,k,count_,previous
  n=size(x);a=real_key(real(x,dp));b=real_key(aimag(x));allocate(codes(n),order(n),work(n))
  do i=1,n
   if(ieee_is_nan(real(x(i),dp)).or.ieee_is_nan(aimag(x(i))))then
    a(i)=huge(1_int64);b(i)=huge(1_int64)
   end if
   order(i)=i
  end do
  width=1
  do while(width<n)
   start=1
   do while(start<=n)
    middle=start+min(width,n-start+1)-1;last=middle+min(width,n-middle);left=start;right=middle+1
    do k=start,last
     if(left>middle)then
      work(k)=order(right);right=right+1
     else if(right>last)then
      work(k)=order(left);left=left+1
     else if(less(order(right),order(left)))then
      work(k)=order(right);right=right+1
     else
      work(k)=order(left);left=left+1
     end if
    end do
    start=last+1
   end do
   order=work
   if(width>n/2)exit
   width=2*width
  end do
  count_=0;previous=0
  do k=1,n
   i=order(k)
   if(previous==0)then
    count_=1
   else if(a(i)/=a(previous).or.b(i)/=b(previous))then
    count_=count_+1
   end if
   codes(i)=count_;previous=i
  end do
 contains
  logical function less(i,j)
   integer,intent(in)::i,j
   less=a(i)<a(j).or.(a(i)==a(j).and.b(i)<b(j))
  end function
 end function
 function vector_codes(labels,finite)result(codes)
  class(*),intent(in)::labels(:)
  logical,intent(in)::finite
  integer,allocatable::codes(:)
  select type(labels)
  type is(integer);codes=integer_codes(int(labels,int64))
  type is(integer(int64));codes=integer_codes(labels)
  type is(real(dp))
   if(finite)call require(all(ieee_is_finite(labels)),'cluster pair labels must be finite')
   codes=integer_codes(real_key(labels))
  type is(real(real32))
   if(finite)call require(all(ieee_is_finite(labels)),'cluster pair labels must be finite')
   codes=integer_codes(real_key(real(labels,dp)))
  type is(complex(dp))
   call require(.not.finite,'complex cluster pair labels are unsupported');codes=complex_codes(labels)
  type is(complex(real32))
   call require(.not.finite,'complex cluster pair labels are unsupported');codes=complex_codes(cmplx(labels,kind=dp))
  type is(logical);codes=integer_codes(int(merge(1,0,labels),int64))
  type is(character(*))
   if(size(labels)==0)then
    allocate(codes(0))
   else
    codes=encode_labels(labels,size(labels))
   end if
  type is(feature_string)
   if(size(labels)==0)then
    allocate(codes(0))
   else
    codes=encode_labels(labels,size(labels))
   end if
  class default;call require(.false.,'unsupported cluster label type')
  end select
 end function
 subroutine paired_codes(labels_true,labels_pred,a,b,finite)
  class(*),intent(in)::labels_true(..),labels_pred(..)
  integer,allocatable,intent(out)::a(:),b(:)
  logical,intent(in)::finite
  select rank(labels_true)
  rank(1);a=vector_codes(labels_true,finite)
  rank default;call require(.false.,'cluster labels must be one-dimensional')
  end select
  select rank(labels_pred)
  rank(1);b=vector_codes(labels_pred,finite)
  rank default;call require(.false.,'cluster labels must be one-dimensional')
  end select
  call require(size(a)==size(b),'cluster information label count mismatch')
 end subroutine
 recursive real(dp)function entropy(labels)result(value)
  class(*),intent(in)::labels(..)
  integer,allocatable::codes(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  select rank(labels)
  rank(1)
   codes=vector_codes(labels,.false.);value=integer_entropy(codes)
  rank(2)
   if(size(labels,1)==0)then
    value=1
   else
    call require(size(labels)>0,'entropy marginal total has a logarithm domain error')
    select type(labels)
    type is(integer);value=entropy(reshape(labels,[size(labels)]))
    type is(integer(int64));value=entropy(reshape(labels,[size(labels)]))
    type is(real(dp));value=entropy(reshape(labels,[size(labels)]))
    type is(real(real32));value=entropy(reshape(labels,[size(labels)]))
    type is(complex(dp));value=entropy(reshape(labels,[size(labels)]))
    type is(complex(real32));value=entropy(reshape(labels,[size(labels)]))
    type is(logical);value=entropy(reshape(labels,[size(labels)]))
    type is(character(*));value=entropy(reshape(labels,[size(labels)]))
    type is(feature_string);value=entropy(reshape(labels,[size(labels)]))
    class default;call require(.false.,'unsupported cluster label type')
    end select
   end if
  rank default;call require(.false.,'entropy requires a vector or matrix')
  end select
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function contingency_counts(labels_true,labels_pred)result(table)
  class(*),intent(in)::labels_true(..),labels_pred(..)
  integer(int64),allocatable::table(:,:)
  integer,allocatable::a(:),b(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call paired_codes(labels_true,labels_pred,a,b,.false.);table=integer_contingency(a,b)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function contingency_smoothed(labels_true,labels_pred,eps)result(table)
  class(*),intent(in)::labels_true(..),labels_pred(..)
  real(dp),intent(in)::eps
  real(dp),allocatable::table(:,:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call require(ieee_is_finite(eps).and.eps>=0,'cluster contingency eps must be finite and nonnegative')
  table=real(contingency_counts(labels_true,labels_pred),dp)+eps
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function contingency_matrix_csr(labels_true,labels_pred,eps)result(table)
  class(*),intent(in)::labels_true(..),labels_pred(..)
  real(dp),intent(in),optional::eps
  type(csr_matrix)::table
  type(label_summary)::info
  integer,allocatable::a(:),b(:)
  integer::i,k
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call require(.not.present(eps),'cannot set contingency eps with CSR output')
  call paired_codes(labels_true,labels_pred,a,b,.false.);call summarize(a,b,info)
  table%n_rows=size(info%row_counts);table%n_cols=size(info%column_counts)
  allocate(table%indptr(table%n_rows+1),table%indices(size(info%cells)),table%data(size(info%cells)))
  k=1;table%indptr(1)=1
  do i=1,table%n_rows
   do while(k<=size(info%cells))
    if(info%row(k)/=i)exit
    table%indices(k)=info%column(k);table%data(k)=real(info%cells(k),dp);k=k+1
   end do
   table%indptr(i+1)=k
  end do
  call table%validate()
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function pair_confusion_matrix(labels_true,labels_pred)result(table)
  class(*),intent(in)::labels_true(..),labels_pred(..)
  integer(int64)::table(2,2)
  integer,allocatable::a(:),b(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call paired_codes(labels_true,labels_pred,a,b,.true.);table=integer_pairs(a,b)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 real(dp)function fowlkes_mallows_score(labels_true,labels_pred,sparse)result(value)
  class(*),intent(in)::labels_true(..),labels_pred(..)
  logical,intent(in),optional::sparse
  integer,allocatable::a(:),b(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call paired_codes(labels_true,labels_pred,a,b,.true.);value=integer_fowlkes(a,b)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
end module
