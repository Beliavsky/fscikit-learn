program test_csc_decomposition
  use sklearn_common,only:dp,require
  use sklearn_decomposition,only:pca,truncated_svd
  use sklearn_csc,only:csc_matrix,csc_from_dense,csr_from_csc
  use sklearn_sparse,only:csr_matrix
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(csc_matrix)::x,original,wide
  type(csr_matrix)::rows
  type(pca)::pc,pr
  type(truncated_svd)::sv,sr
  real(dp)::data(48,7)
  real(dp),allocatable::a(:,:),b(:,:),v(:),tail(:)
  integer::i,j,k,m,seed
  character(32)::mode
  call get_command_argument(1,mode)
  do j=1,7
    do i=1,48
      data(i,j)=0
      if(mod(i+2*j,3)==0)data(i,j)=sin(real(i*j,dp))+.1_dp*j
    end do
  end do
  x=csc_from_dense(data)
  ! Noncanonical columns, duplicate entries, explicit zeros and unused capacity.
  original=x;m=x%nnz();deallocate(x%data,x%indices)
  allocate(x%data(2*m+1),x%indices(2*m+1));k=1
  do j=1,7
    x%indptr(j)=k
    do i=original%indptr(j+1)-1,original%indptr(j),-1
      x%data(k:k+1)=original%data(i)*.5_dp
      x%indices(k:k+1)=original%indices(i);k=k+2
    end do
  end do
  x%indptr(8)=k;x%data(k)=0;x%indices(k)=1
  original=x;rows=csr_from_csc(x)
  pc%n_components=3;pc%svd_solver='arpack';sv%n_components=3;sv%algorithm='arpack'
  select case(trim(mode))
  case('nan');x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call pc%fit(x)
  case('tail');x%data(k)=ieee_value(0._dp,ieee_quiet_nan);call pc%fit(x)
  case('svd_tail');x%data(k)=ieee_value(0._dp,ieee_quiet_nan);call sv%fit(x)
  case('solver');pc%svd_solver='full';call pc%fit(x)
  case('width');call pc%fit(x);x%n_cols=6;x%indptr=x%indptr(:7);a=pc%transform(x)
  case('unfitted');a=sv%transform(x)
  case('pointer');x%indptr(2)=0;call sv%fit(x)
  case('');continue
  case default;error stop 'unknown guard'
  end select
  if(len_trim(mode)>0)error stop 'guard unexpectedly accepted'
  do seed=0,1
    do j=1,3
      pc=pca();pc%n_components=3;pc%random_state=seed
      select case(j)
      case(1);pc%svd_solver='auto'
      case(2);pc%svd_solver='arpack'
      case(3);pc%svd_solver='covariance_eigh'
      end select
      do i=0,1
        pc%whiten=i==1;pr=pc
        a=pc%fit_transform(x);b=pr%fit_transform(rows)
        call require(maxval(abs(a-b))<1.e-12_dp,'CSC PCA fit_transform matches sparse core')
        a=pc%transform(x);b=pr%transform(rows)
        call require(maxval(abs(a-b))<1.e-12_dp,'CSC PCA transform matches sparse core')
        a=pc%inverse_transform(csc_from_dense(a));b=pr%inverse_transform(pr%transform(rows))
        call require(maxval(abs(a-b))<1.e-12_dp,'CSC PCA inverse with whitening')
        call pc%fit(x)
        call require(maxval(abs(pc%components_-pr%components_))<1.e-12_dp,'CSC PCA separate fit')
      end do
    end do
    do j=1,2
      sv=truncated_svd();sv%n_components=3;sv%random_state=seed;sv%algorithm='arpack'
      if(j==2)sv%algorithm='randomized'
      sr=sv;a=sv%fit_transform(x);b=sr%fit_transform(rows)
      call require(maxval(abs(a-b))<1.e-12_dp,'CSC SVD fit_transform')
      a=sv%transform(x);b=sr%transform(rows)
      call require(maxval(abs(a-b))<1.e-12_dp,'CSC SVD transform')
      call sv%fit(x)
      call require(maxval(abs(sv%components_-sr%components_))<1.e-12_dp,'CSC SVD separate fit')
    end do
  end do
  call require(all(x%indptr==original%indptr).and.all(x%indices==original%indices), &
    'CSC decomposition preserves indices and pointers')
  v=x%data(:2*m);tail=original%data(:2*m)
  call require(all(v==tail),'CSC decomposition preserves active values')
  ! A dense 65536 x 8192 workspace would require 4 GiB; sparse input has two entries.
  wide%n_rows=65536;wide%n_cols=8192
  allocate(wide%indptr(8193),wide%indices(2),wide%data(2))
  wide%indptr=3;wide%indptr(1)=1;wide%indptr(2)=2
  wide%indices=[1,2];wide%data=[3._dp,2._dp]
  sv=truncated_svd();sv%n_components=1;sv%algorithm='arpack'
  call sv%fit(wide)
  call require(abs(sv%singular_values_(1)-3)<1.e-10_dp,'wide CSC avoids dense feature workspace')
  pc=pca();pc%n_components=1;pc%svd_solver='arpack'
  call pc%fit(wide)
  call require(pc%n_features_in_==8192,'wide CSC PCA implicit centering')
  print '(a)','CSC decomposition PASS'
end program
