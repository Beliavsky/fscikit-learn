program reference_incremental_csc_driver
  use sklearn_common,only:dp
  use sklearn_incremental_pca,only:incremental_pca
  use sklearn_sparse,only:csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_dense
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(incremental_pca)::model
  type(csc_matrix)::x
  real(dp),allocatable::data(:,:),q(:,:),z(:,:),t(:,:),back(:,:)
  integer::n,p,m,k,b,w,variant,qformat,iformat,i,j,e
  read(*,*)n,p,m,k,b,w,variant,qformat,iformat
  allocate(data(n,p),q(m,p));read(*,*)data;read(*,*)q
  model%n_components=k;model%batch_size=b;model%whiten=w==1
  call model%fit(data)
  x=csc_from_dense(data)
  if(variant==1)then
    deallocate(x%data,x%indices);allocate(x%data(3*n*p),x%indices(3*n*p))
    e=1;x%indptr(1)=1
    do j=1,p
      do i=n,1,-1
        x%indices(e:e+2)=i;x%data(e:e+2)=[.6_dp*data(i,j),.4_dp*data(i,j),0._dp];e=e+3
      end do
      x%indptr(j+1)=e
    end do
  else if(variant==2.or.variant==3)then
    x%indices=[x%indices,1];x%data=[x%data,99._dp]
    if(variant==2)x%data(size(x%data))=ieee_value(0._dp,ieee_quiet_nan)
  else if(variant==4)then
    x%data(1)=ieee_value(0._dp,ieee_quiet_nan)
  end if
  z=model%fit_transform(x)
  select case(qformat)
  case(0);t=model%transform(q)
  case(1);t=model%transform(csr_from_dense(q))
  case(2);t=model%transform(csc_from_dense(q))
  end select
  select case(iformat)
  case(0);back=model%inverse_transform(t)
  case(1);back=model%inverse_transform(csr_from_dense(t))
  case(2);back=model%inverse_transform(csc_from_dense(t))
  end select
  write(*,'(*(es25.16e3,1x))')model%components_,model%mean_,model%var_,model%singular_values_, &
    model%explained_variance_,model%explained_variance_ratio_,model%noise_variance_, &
    real([model%n_samples_seen_,model%n_features_in_,model%n_components_,model%batch_size_],dp),z,t,back
end program
